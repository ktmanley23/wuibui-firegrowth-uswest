"""Match two FIRED runs spatially, then explore fire speed as an alternative outcome.
Run from the WUI repository root. Original polygons and results are not modified.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import pyogrio
import shapely
from src.data import prepare, CONFS, CLASSES, offset
from src.models import fit
from preprocessing.inputs import load_inputs


def ids(s):
    return s.astype('string').str.strip().str.replace(r'^(\d+)\.0+$', r'\1', regex=True)


def dates(s):
    return pd.to_datetime(s, format='mixed', errors='raise', utc=True).dt.tz_localize(None).dt.normalize()


def normalize(d):
    d = d.copy()
    for c in ['id', 'did']:
        d[c] = ids(d[c])
    d['date'] = dates(d.date)
    if d[['id', 'did', 'date']].isna().any().any() or d.did.duplicated().any() or d.duplicated(['id', 'date']).any():
        raise ValueError('Missing or duplicate FIRED identifiers/dates')
    return d


def polygons(g):
    if g.crs is None:
        raise ValueError('Missing CRS')
    g = g.to_crs(5070).copy()
    bad = ~g.geometry.is_valid & g.geometry.notna()
    if bad.any():
        g.loc[bad, 'geometry'] = shapely.make_valid(g.geometry[bad].to_numpy())
    return g[g.geometry.notna() & ~g.geometry.is_empty & g.geometry.area.gt(0)].copy()


def previous(d):
    d = d.sort_values(['id', 'date']).copy()
    d['prev_did'] = d.groupby('id').did.shift()
    d['prev_date'] = d.groupby('id').date.shift()
    return d


def reciprocal(pairs, left, right, score, margin=.10):
    """Mutual best, rejecting near ties in either direction."""
    p = pairs.sort_values(score, ascending=False).copy()
    if p.empty:
        return p
    for key in (left, right):
        second = p.groupby(key, sort=False)[score].nth(1)
        # nth preserves the original index, so map by the actual key.
        runner = p.loc[second.index].set_index(key)[score]
        p[key + '_margin'] = p[score] - p[key].map(runner).fillna(0)
    a = p.drop_duplicates(left)
    b = p.drop_duplicates(right)[[left, right]]
    a = a.merge(b, on=[left, right], validate='one_to_one')
    return a[(a[left + '_margin'] >= margin) & (a[right + '_margin'] >= margin)].copy()


def daily_pairs(old, new):
    """Same calendar day, intersecting polygons; positive-area intersections only."""
    old = old.reset_index(drop=True)
    new = new.reset_index(drop=True)
    new = new.rename(columns={'did': 'speed_did', 'id': 'speed_id', 'date': 'speed_date'})
    j = gpd.sjoin(old[['did','id','date','geometry']], new[['speed_did','speed_id','speed_date','geometry']], predicate='intersects', how='inner')
    j = j[j.date.eq(j.speed_date)].copy()
    if j.empty:
        return pd.DataFrame(columns=['did','id','date','speed_did','speed_id','inter_km2','iou'])
    a = j.geometry.to_numpy()
    b = new.geometry.iloc[j.index_right.to_numpy()].to_numpy()
    inter = shapely.area(shapely.intersection(a, b))
    j['inter_km2'] = inter / 1e6
    j['iou'] = inter / (shapely.area(a) + shapely.area(b) - inter)
    return pd.DataFrame(j.loc[j.inter_km2.gt(0), ['did','id','date','speed_did','speed_id','inter_km2','iou']])


def match(old_path, speed_path, archive, out, old_events, speed_events):
    print('Reading original FIRED geometry...', flush=True)
    old = normalize(pyogrio.read_dataframe(old_path, columns=['id','did','date','dy_ar_km2']))
    # Use all archived observations, not just treated fires, to detect competing links.
    old = old[old.did.isin(archive.did)].copy()
    ck = old.drop(columns='geometry').merge(archive[['did','id','date','growth_raw']], on='did', suffixes=('_poly','_archive'), validate='one_to_one')
    good = ck.id_poly.eq(ck.id_archive) & ck.date_poly.eq(ck.date_archive) & np.isclose(ck.dy_ar_km2, ck.growth_raw, rtol=1e-5, atol=1e-5)
    print(f'Original geometry/archive agreement: {good.sum():,}/{len(archive):,}', flush=True)
    if not good.all() or len(ck) != len(archive):
        raise ValueError('Original daily polygons do not fully agree with the archive. Verify --original points to the original FIRED run.')
    old = polygons(old)
    print(f'Usable original geometries: {len(old):,}', flush=True)
    cols = ['id','did','date','ig_date','dy_ar_km2','tot_ar_km2','fire_speed','vec_dist','event_day']
    meta = normalize(pyogrio.read_dataframe(speed_path, columns=cols, read_geometry=False, fid_as_index=True))
    meta['fire_speed'] = pd.to_numeric(meta.fire_speed, errors='coerce')
    meta = previous(meta)
    meta['gap_days'] = (meta.date - meta.prev_date).dt.days
    valid = np.isfinite(meta.fire_speed) & meta.fire_speed.ge(0)
    print('\nSpeed availability by first versus later mapped observation:')
    print(pd.crosstab(meta.prev_did.isna().map({True:'First',False:'Later'}), valid, margins=True).to_string(), flush=True)
    print('Speed availability by calendar gap:')
    print(meta.assign(valid=valid).groupby('gap_days').valid.agg(['size','sum']).head(15).to_string(), flush=True)
    # FID reads avoid loading the cumulative-geometry attribute or all CONUS geometries at once.
    results = []
    for year, a in old.groupby(old.date.dt.year):
        fids = meta.index[meta.date.isin(a.date.unique())].to_numpy()
        yearly = []
        for start in range(0,len(fids),8000):
            b = normalize(pyogrio.read_dataframe(speed_path, columns=['id','did','date'], fids=fids[start:start+8000], use_arrow=False))
            b = polygons(b)
            yearly.append(daily_pairs(a,b))
        if yearly:
            p = pd.concat(yearly, ignore_index=True)
            results.append(p)
            print(f'{year}: {len(a):,} original polygons; {len(p):,} spatial/date candidate pairs', flush=True)
    if not results:
        raise ValueError('No shared dates')
    pairs = pd.concat(results, ignore_index=True)
    if pairs.empty:
        raise ValueError('No spatial matches on common dates')
    pairs.to_csv(out/'daily_candidates.csv.gz', index=False)
    # Candidate event links come from daily intersections on common dates.
    # Compare complete event perimeters separately to detect split/merged events.
    ev = pairs.groupby(['id','speed_id'], as_index=False).inter_km2.sum()
    def event_geometry(path, wanted):
        keys = pyogrio.read_dataframe(path, columns=['id'], read_geometry=False, fid_as_index=True)
        keys['id'] = ids(keys.id)
        if keys.id.duplicated().any():
            raise ValueError(f'Duplicate event IDs in {path}')
        fids = keys.index[keys.id.isin(wanted)].to_numpy()
        chunks = [pyogrio.read_dataframe(path, columns=['id'], fids=fids[i:i+4000], use_arrow=False) for i in range(0,len(fids),4000)]
        if not chunks:
            raise ValueError(f'No corresponding event IDs in {path}')
        g = polygons(pd.concat(chunks, ignore_index=True))
        g['id'] = ids(g.id)
        return g.set_index('id').geometry
    print('Comparing complete event perimeters...', flush=True)
    og = event_geometry(old_events, ev.id.unique())
    if speed_events is not None:
        ng = event_geometry(speed_events, ev.speed_id.unique())
    else:
        # The daily-only delivery contains newly mapped burn polygons. Union all
        # mapped days for each candidate event, including dates outside the archive.
        wanted = set(ev.speed_id)
        source = meta.loc[meta.id.isin(wanted)]
        print(f'Reconstructing {source.id.nunique():,} event perimeters from {len(source):,} daily polygons...', flush=True)
        unions = []
        # Partition by event identity so no event is split between batches.
        keys = source.id.unique()
        for start in range(0, len(keys), 500):
            fids = source.index[source.id.isin(keys[start:start+500])].to_numpy()
            chunks = [polygons(pyogrio.read_dataframe(speed_path, columns=['id'], fids=fids[i:i+4000], use_arrow=False)) for i in range(0,len(fids),4000)]
            g = gpd.GeoDataFrame(pd.concat(chunks,ignore_index=True),geometry='geometry',crs=5070)
            g['id'] = ids(g.id)
            unions.append(g.dissolve(by='id').geometry)
        ng = pd.concat(unions)
        if ng.index.duplicated().any():
            raise ValueError('Duplicate reconstructed event identifiers')
    ev['old_overlap_share'] = ev.inter_km2 / ev.groupby('id').inter_km2.transform('sum')
    ev['new_overlap_share'] = ev.inter_km2 / ev.groupby('speed_id').inter_km2.transform('sum')
    ev = ev[ev.id.isin(og.index) & ev.speed_id.isin(ng.index)].copy()
    if ev.empty:
        raise ValueError('No matched event perimeters available')
    aa = og.reindex(ev.id).to_numpy()
    bb = ng.reindex(ev.speed_id).to_numpy()
    ix = shapely.area(shapely.intersection(aa,bb))
    ev['event_iou'] = ix / (shapely.area(aa) + shapely.area(bb) - ix)
    ev.to_csv(out/'event_candidates.csv',index=False)
    e = reciprocal(ev,'id','speed_id','event_iou')
    e = e[['id','speed_id','event_iou','old_overlap_share','new_overlap_share']]
    e.to_csv(out/'reciprocal_event_matches.csv',index=False)
    m = reciprocal(pairs,'did','speed_did','iou')
    m = m.merge(e,on=['id','speed_id'],how='left',validate='many_to_one')
    old_hist = previous(archive[['id','did','date']])[['did','prev_did','prev_date']]
    m = m.merge(old_hist,on='did',validate='one_to_one')
    keep = ['did','fire_speed','prev_did','prev_date','gap_days','dy_ar_km2','event_day','vec_dist']
    speed = meta[keep].rename(columns={c:'speed_'+c for c in keep if c!='fire_speed'})
    m = m.merge(speed,on='speed_did',validate='one_to_one')
    lookup = m.set_index('did')
    m['previous_iou'] = m.prev_did.map(lookup.iou)
    m['previous_pair_agrees'] = m.prev_did.map(lookup.speed_did).eq(m.speed_prev_did).fillna(False) & m.prev_date.eq(m.speed_prev_date)
    m['event_consistent'] = m.event_iou.notna() & m.old_overlap_share.ge(.90) & m.new_overlap_share.ge(.90)
    m['valid_speed'] = np.isfinite(m.fire_speed) & m.fire_speed.ge(0)
    # Check numerical consistency of the supplied developmental fields.
    # This check does not establish whether values are elapsed-day-normalized.
    m['speed_vec_dist'] = pd.to_numeric(m.speed_vec_dist,errors='coerce')
    q = m.loc[m.valid_speed & m.previous_pair_agrees & m.previous_iou.ge(.95) & m.iou.ge(.95) & m.event_consistent & m.event_iou.ge(.75)]
    if q.empty:
        raise ValueError('No strict matched nonnegative vector measurements')
    eligible = m.loc[m.valid_speed & m.previous_pair_agrees & m.previous_iou.ge(.50) & m.iou.ge(.50) & m.event_consistent & m.event_iou.ge(.75)]
    agree = np.isfinite(eligible.speed_vec_dist) & np.isclose(eligible.fire_speed,eligible.speed_vec_dist,rtol=1e-5,atol=1e-5)
    if not agree.all():
        raise ValueError(f'fire_speed and vec_dist disagree on {(~agree).sum():,} eligible matches; confirm the new vector definition before fitting.')
    m.to_csv(out/'reciprocal_daily_matches.csv',index=False)
    import json
    (out/'match_source.json').write_text(json.dumps(dict(source_file=speed_path.name, event_geometry='complete daily-polygon unions' if speed_events is None else 'supplied event perimeters', eligible_vector_distance_agreement=int(agree.sum()), strict_matches_full_archive=len(q)),indent=2)+'\n')
    return m


def explore(archive, m, out):
    a = archive[archive.agreement].copy()
    # Retain original treatment, covariates, grouping, and growth cap; never recompute on matched subset.
    a = a.merge(m.drop(columns=['id','date'],errors='ignore'),on='did',how='left',validate='one_to_one')
    print('\nDaily overlap and speed coverage:', flush=True)
    summaries, models = [], []
    def run(g, label, group, outcome, conf=CONFS):
        if len(g) == 0 or g.groupby('id').treated.nunique().eq(2).sum() < 10:
            print(f'  Skip {label}/{group}/{outcome}: fewer than 10 fires with exposure variation', flush=True)
            return
        try:
            r, balance = fit(g,conf,y=outcome)
            models.append(dict(sample=label,group=group,outcome=outcome,max_abs_smd=balance.smd_after.abs().max(),**r))
        except (ValueError,np.linalg.LinAlgError) as ex:
            print(f'  Skip {label}/{group}/{outcome}: {ex}',flush=True)
    run(a,'Full original','Overall','growth')
    for cutoff in [.50,.75,.90,.95,.99]:
        spatial = a.iou.ge(cutoff)
        coherent = spatial & a.event_consistent.eq(True) & a.event_iou.ge(.75)
        history = coherent & a.previous_pair_agrees.eq(True) & a.previous_iou.ge(cutoff)
        for label,mask in [('Daily',spatial),('Event-consistent',coherent),('Previous-polygon-consistent',history)]:
            good = mask & a.valid_speed.eq(True)
            g = a[good].copy()
            summaries.append(dict(match=label,iou=cutoff,spatial_links=int(mask.sum()),valid_speed=len(g),fires=g.id.nunique(),mixed_fires=int(g.groupby('id').treated.nunique().eq(2).sum()),treated=int(g.treated.sum()),control=int(g.treated.eq(0).sum()),treated_retained=g.treated.sum()/a.treated.sum(),control_retained=g.treated.eq(0).sum()/a.treated.eq(0).sum(),median_speed=g.fire_speed.median(),mean_speed=g.fire_speed.mean()))
            if cutoff >= .90 and label != 'Daily':
                name = f'{label} IoU>={cutoff:g}'
                for outcome in ['growth','fire_speed']:
                    run(g,name,'Overall',outcome)
                if cutoff == .95 and label == 'Previous-polygon-consistent':
                    for grp, sub in [('Intermix',g[g.wui_class.str.startswith(('1_','3_'))]),('Interface',g[g.wui_class.str.startswith(('2_','4_'))])] + [(v,g[g.wui_class.eq(k)]) for k,v in CLASSES.items()]:
                        for outcome in ['growth','fire_speed']:
                            run(sub,name,grp,outcome)
                    g.to_csv(out/'strict_matched_sample.csv.gz',index=False)
                    tighter = g[g.event_iou.ge(.90)]
                    for outcome in ['growth','fire_speed']:
                        run(tighter,name+'; event IoU>=0.90','Overall',outcome)
                        run(g[g.speed_gap_days.eq(1)],name+'; consecutive calendar dates','Overall',outcome)
    # Check whether original growth findings survive identical selection.
    summary = pd.DataFrame(summaries)
    summary.to_csv(out/'match_summary.csv',index=False)
    print(summary[['match','iou','spatial_links','valid_speed','fires','mixed_fires','treated_retained','control_retained']].to_string(index=False),flush=True)
    r = pd.DataFrame(models)
    r.to_csv(out/'exploratory_models.csv',index=False)
    if not r.empty:
        print('\nExploratory estimates (growth=km²/day; fire_speed=km per mapped interval):')
        print(r[['sample','group','outcome','estimate','ci_lo','ci_hi','n','mixed_fires','max_abs_smd']].to_string(index=False),flush=True)
    print(f'\nOutputs: {out.resolve()}\nSpatial agreement is not validation of the speed algorithm. Verify vector construction before manuscript use.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('speed',type=Path)
    p.add_argument('--original',type=Path,help='Original FIRED daily shapefile (default: local_inputs.json daily_raw)')
    p.add_argument('--original-events',type=Path,help='Original event polygons (default: local_inputs.json event_raw)')
    p.add_argument('--speed-events',type=Path,help='Speed event polygons (default: sibling _events.gpkg)')
    p.add_argument('--out',type=Path,default=Path('results/fired_speed_checks/spatial'))
    p.add_argument('--match-only',action='store_true',help='Build crosswalk without exploratory model fits')
    p.add_argument('--reuse-matches',action='store_true',help='Reuse saved reciprocal_daily_matches.csv; no spatial processing')
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    a = prepare()
    a['id'],a['did'] = ids(a.id),ids(a.did)
    if args.reuse_matches:
        m = pd.read_csv(args.out/'reciprocal_daily_matches.csv',dtype={'did':'string','id':'string','speed_did':'string','speed_id':'string'})
    else:
        orig = args.original or load_inputs()['daily_raw']
        orig_events = args.original_events or load_inputs()['event_raw']
        speed_events = args.speed_events or args.speed.with_name(args.speed.name.replace('_daily.gpkg','_events.gpkg'))
        if args.speed_events and not speed_events.is_file():
            p.error('Explicit --speed-events file does not exist')
        if speed_events == args.speed or not speed_events.is_file():
            speed_events = None
        m = match(orig,args.speed,a,args.out,orig_events,speed_events)
    if not args.match_only:
        explore(a,m,args.out)

if __name__ == '__main__':
    main()
