"""Reproducible descriptive progression maps for the four fires in Fig. S1.

The inputs are daily newly mapped burns (not cumulative perimeter polygons).
The map colors classify each daily polygon by its dominant WUI class; they
do not depict the spatial distribution of WUI within that polygon.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

# Exactly the four fires and snapshots in the submitted figure.
CASES = (
    (6259, 'Palisades Fire', 'January 7, 2025', (0,1,2,3,5,7)),
    (878, 'Camp Fire', 'November 8, 2018', (0,8,9,10,11,32)),
    (49101, 'Black Forest Fire', 'June 11, 2013', (0,3,4,5,7,11)),
    (2483, 'Tubbs Fire', 'October 8, 2017', (0,5,6,7,8,21)),
)
IDS = [x[0] for x in CASES]
PERCENT = [f'pct_cls_{i}' for i in range(1,5)]
ATTRIBUTES = ['id','did','date','ig_date','dy_ar_km2','bui_sum',*PERCENT]
FT2_TO_M2 = 0.09290304
COLORS = {'Forest/shrub intermix':'#633e29',
          'Forest/shrub interface':'#c3a568',
          'Grass intermix':'#23765c', 'Grass interface':'#9abf55',
          'No WUI':'#b8b8b8'}
INK = '#173c50'
BARS = '#34383d'
GOLD = '#e0a229'


def dates(d):
    d = d.copy()
    for c in ('date','ig_date'):
        d[c] = pd.to_datetime(d[c], format='mixed', errors='raise').dt.normalize()
    d['id'] = pd.to_numeric(d.id, errors='raise').astype(int)
    if d.duplicated(['id','date']).any():
        raise ValueError('More than one polygon/record per fire and mapped date.')
    return d


def classify(d):
    """Dominant native WUI raster class; no inferred forest/shrub split."""
    p = d[PERCENT].apply(pd.to_numeric, errors='raise').fillna(0)
    group = p.to_numpy().argmax(axis=1) + 1
    labels = np.select([group==1,group==2,group==3,group==4],
                       ['Forest/shrub intermix','Forest/shrub interface',
                        'Grass intermix','Grass interface'], default='No WUI')
    return np.where(p.max(axis=1)>0, labels, 'No WUI')


def prepare(d):
    d = dates(d).sort_values(['id','date']).copy()
    for c in ['dy_ar_km2','bui_sum']:
        d[c] = pd.to_numeric(d[c], errors='raise')
    d['bui_sum'] = d.bui_sum.fillna(0)
    if d.dy_ar_km2.isna().any() or (d[['dy_ar_km2','bui_sum']]<0).any().any():
        raise ValueError('Invalid growth or exposure values.')
    d['day'] = (d.date-d.ig_date).dt.days
    d['wui_type'] = classify(d)
    d['bui_m2'] = d.bui_sum * FT2_TO_M2
    d['cum_area'] = d.groupby('id').dy_ar_km2.cumsum()
    for fid, name, _, snapshots in CASES:
        s = d[d.id.eq(fid)]
        if s.empty or s.ig_date.nunique()!=1 or s.day.min()!=0:
            raise ValueError(f'Incomplete fire history: {name}')
        if not set(snapshots).issubset(s.day) or s.day.max()!=snapshots[-1]:
            raise ValueError(f'{name}: mapped dates no longer agree with the submitted figure (expected {snapshots}; found {list(s.day)}).')
        if not s.bui_m2.gt(0).any():
            raise ValueError(f'{name}: no mapped positive BUI.')
    return d


def extract(shapefile, archive, output):
    """Recover exact daily geometry from the original notebook input;
    cross-check dates, area, exposure, WUI fractions against the archived daily data.
    """
    import geopandas as gpd
    where = 'id IN (' + ','.join(map(str,IDS)) + ')'
    cols = ATTRIBUTES
    try:
        g = gpd.read_file(shapefile, columns=cols, where=where)
    except Exception:
        g = gpd.read_file(shapefile, columns=cols,
                          where='id IN ('+','.join(f"'{i}'" for i in IDS)+')')
    if set(pd.to_numeric(g.id,errors='raise')) != set(IDS):
        # The DBF field may store ID as character rather than numeric.
        g = gpd.read_file(shapefile, columns=cols,
                          where='id IN ('+','.join(f"'{i}'" for i in IDS)+')')
    if set(pd.to_numeric(g.id,errors='raise')) != set(IDS):
        raise ValueError('The original notebook shapefile does not contain all four selected fires. Provide --source with the complete original shapefile.')
    if g.crs is None or g.geometry.isna().any() or g.geometry.is_empty.any():
        raise ValueError('Missing fire geometry or CRS.')
    g = dates(g)
    source = pd.read_csv(archive, usecols=ATTRIBUTES, dtype={'did':str}, low_memory=False)
    source = dates(source[source.id.astype(str).str.replace(r'\.0+$','',regex=True).isin(map(str,IDS))])
    z = g.drop(columns='geometry').merge(source, on=['id','date'], suffixes=('_shape','_csv'), how='outer', indicator=True, validate='one_to_one')
    if not z._merge.eq('both').all():
        raise ValueError('Different mapped dates in original geometry and archived full daily history.')
    if not z.ig_date_shape.eq(z.ig_date_csv).all():
        raise ValueError('Different mapped ignition dates.')
    def norm_id(s): return s.astype(str).str.replace(r'\.0+$','',regex=True)
    if not norm_id(z.did_shape).eq(norm_id(z.did_csv)).all():
        raise ValueError('Different daily polygon IDs.')
    for c in ['dy_ar_km2','bui_sum',*PERCENT]:
        x = pd.to_numeric(z[c+'_shape'],errors='raise').fillna(0)
        y = pd.to_numeric(z[c+'_csv'],errors='raise').fillna(0)
        if not np.allclose(x,y,rtol=1e-5,atol=1e-5):
            raise ValueError(f'Original shape and archived data disagree for {c}.')
    # Use archived numeric attributes and original matched geometry.
    g = g[['id','date','geometry']].merge(source,on=['id','date'],validate='one_to_one')
    g = g.to_crs(5070)
    validate = prepare(g)
    print('Matched',len(g),'daily polygons to archived records.')
    print(summary(validate).to_string(index=False))
    output.parent.mkdir(parents=True,exist_ok=True)
    for c in ['date','ig_date']: g[c] = g[c].dt.strftime('%Y-%m-%d')
    g.to_file(output, layer='daily', driver='GPKG', index=False)


def summary(d):
    rows = []
    for fid,name,*_ in CASES:
        s = d[d.id.eq(fid)]
        rows.append(dict(fire=name,id=fid,mapped_days=len(s),
                    mapped_ignition=s.ig_date.iloc[0].date().isoformat(),
                    final_km2=s.dy_ar_km2.sum(),last_mapped_day=int(s.day.max()),
                    total_bui_m2=s.bui_m2.sum(),
                    encounter_day=int(s.loc[s.bui_m2.gt(0),'day'].min()),
                    maximum_growth_day=int(s.loc[s.dy_ar_km2.idxmax(),'day']),
                    maximum_growth_km2=s.dy_ar_km2.max()))
    return pd.DataFrame(rows)


def render(path, out):
    import geopandas as gpd
    d = prepare(gpd.read_file(path).to_crs(5070))
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.linewidth':0.65,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    fig = plt.figure(figsize=(9,10.7),facecolor='white')
    outer = fig.add_gridspec(4,1,left=.105,right=.905,top=.957,bottom=.105,hspace=.32)
    for i,(fid,name,ignition,snapshots) in enumerate(CASES):
        s = d[d.id.eq(fid)].copy()
        row = outer[i].subgridspec(2,6,height_ratios=[1.1,1],hspace=.38,wspace=.075)
        xmin,ymin,xmax,ymax = s.total_bounds
        xc,yc = (xmin+xmax)/2,(ymin+ymax)/2
        extent = 1.10*max(xmax-xmin,ymax-ymin)
        if extent<=0: raise ValueError(f'Empty extent for {name}')
        for j,day in enumerate(snapshots):
            ax = fig.add_subplot(row[0,j])
            hist = s[s.day.le(day)]
            hist.plot(ax=ax,color=hist.wui_type.map(COLORS).tolist(),edgecolor='none')
            today = hist[hist.day.eq(day)]
            today.boundary.plot(ax=ax,color='#343434',linewidth=.32)
            ax.set(xlim=(xc-extent/2,xc+extent/2),ylim=(yc-extent/2,yc+extent/2),aspect='equal')
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_facecolor('#f6f6f6')
            for spine in ax.spines.values(): spine.set_color('#dedede')
            ax.set_title(f'Day {day}',fontsize=8,pad=2)
            if j==0:
                # Header anchored to the row, not a map title.
                bbox=ax.get_position()
                fig.text(outer[i].get_position(fig).x0,bbox.y1+.026,
                         f'{name}  ·  {ignition}',fontsize=11.1,fontweight='medium',ha='left')
            if j==5:
                # A small approximate distance reference in the projected map.
                value=max((v for v in [0.1,0.2,0.5,1,2,5,10,20,50,100] if v*1000<=extent*.38), default=extent*.25/1000)
                x=xc-extent*.43; y=yc-extent*.42
                ax.plot([x,x+value*1000],[y,y],color='#303030',linewidth=1.2)
                ax.text(x+value*500,y+extent*.023,f'{value:g} km',ha='center',va='bottom',fontsize=6.5,
                        path_effects=[pe.withStroke(linewidth=2,foreground='white')])
        ax=fig.add_subplot(row[1,:])
        ax2=ax.twinx()
        ax2.bar(s.day,s.bui_m2/1e6,width=.78,color=BARS,alpha=.82,linewidth=0,zorder=1)
        ax.set_zorder(ax2.get_zorder()+1); ax.patch.set_visible(False)
        # Narrow categorical strip preserves the original daily WUI context,
        # without the former heavy background shading; gaps remain uncolored.
        for z in s.itertuples():
            ax.axvspan(z.day-.44,z.day+.44,ymin=0,ymax=.062,
                       color=COLORS[z.wui_type],ec='none',zorder=3)
        ax.plot(s.day,s.cum_area,color=INK,linewidth=1.8,marker='o',markersize=2.7,zorder=5,
                path_effects=[pe.Stroke(linewidth=3.1,foreground='white'),pe.Normal()])
        first=int(s.loc[s.bui_m2.gt(0),'day'].min())
        peak=s.loc[s.dy_ar_km2.idxmax()]
        ax.axvline(first,color=GOLD,linestyle=(0,(3,2)),linewidth=1.35,zorder=4)
        ax.scatter(peak.day,peak.cum_area,marker='*',s=74,color=GOLD,edgecolor='#6b4b05',linewidth=.5,zorder=6)
        ax.set_xlim(-.5,s.day.max()+.5)
        ax.set_ylim(0,max(1,s.cum_area.max()*1.12))
        ax2.set_ylim(0,max(.01,s.bui_m2.max()/1e6*1.14))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax2.yaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_major_locator(MaxNLocator(10,integer=True))
        ax.set_xlabel('Days since mapped ignition',labelpad=2)
        ax.set_ylabel('Cumulative area\n(km²)',color=INK,labelpad=4)
        ax2.set_ylabel('Building exposure\n(million m²)',color=BARS,labelpad=5)
        ax.tick_params(axis='y',colors=INK,length=3)
        ax2.tick_params(axis='y',colors=BARS,length=3)
        ax.tick_params(axis='x',length=3,pad=2)
        ax.spines['top'].set_visible(False); ax2.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False); ax2.spines['left'].set_visible(False)
        ax2.spines['bottom'].set_visible(False)
        ax.grid(axis='y',alpha=.18,linewidth=.5)
    legend1=[Patch(facecolor=c,edgecolor='none',label=k) for k,c in COLORS.items()]
    legend2=[Line2D([0],[0],color=INK,lw=1.8,label='Cumulative burned area'),
             Patch(facecolor=BARS,label='Daily building exposure'),
             Line2D([0],[0],color=GOLD,lw=1.4,ls='--',label='First positive BUI'),
             Line2D([0],[0],color=GOLD,marker='*',markeredgecolor='#6b4b05',linestyle='None',markersize=8,label='Maximum growth day'),
             Line2D([0],[0],color='#343434',lw=.75,label='Current day outline')]
    fig.legend(handles=legend1,loc='lower center',bbox_to_anchor=(.5,.043),ncol=3,
               frameon=False,columnspacing=1.4,handlelength=1.2,fontsize=8.4)
    fig.legend(handles=legend2,loc='lower center',bbox_to_anchor=(.5,.008),ncol=3,
               frameon=False,columnspacing=1.7,fontsize=8.4)
    for ext in ['pdf','png','svg']:
        fig.savefig(out/f'FigS01.{ext}',dpi=300,facecolor='white')
    plt.close(fig)
    summary(d).to_csv(out/'FigS01_case_summary.csv',index=False)
    print(summary(d).to_string(index=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('data/reproduction/fig_s1_daily.gpkg'))
    p.add_argument('--out',type=Path,default=Path('results/figures'))
    p.add_argument('--extract-from',type=Path,help='Optional original notebook daily shapefile; only needed when rebuilding portable inputs.')
    p.add_argument('--daily-archive',type=Path,default=Path('data/fired_uswest_daily_with_bui.zip'))
    a=p.parse_args()
    if a.extract_from:
        if a.input.exists(): p.error('Extraction output already exists; choose a new path.')
        extract(a.extract_from,a.daily_archive,a.input)
    render(a.input,a.out)

if __name__=='__main__':
    main()
