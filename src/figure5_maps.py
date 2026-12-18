"""Figure 5 maps, with the original geographic layout and shared scales."""
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1 import make_axes_locatable
from preprocessing.inputs import load_inputs
from src.data import FT2_TO_M2, CLASSES
from src.descriptive_figures import WEST, COLORS
from src.figures import save

PALETTE = dict(zip(CLASSES, COLORS))
PERIODS = [(2001, 2012), (2013, 2024)]
PERIOD_LABELS = ['2001–2012','2013–2024']
BUI_SIZES = np.array([3, 25, 100, 300])
EFFECT_BREAKS = [2.5, 5, 15, 25, 40]
EFFECT_SIZES = np.array([6,22,65,140,260,440])
BANDWIDTH = 133000.0


def load_map_data(estimates, paths):
    # Top panels retain the event-level WUI/BUI definition used in Fig. 2.
    e = pd.read_csv(paths['event_csv'], usecols=['id','wui_pcttot','bui_sum'])
    e = e[e.wui_pcttot.gt(0) & e.bui_sum.gt(0)].copy()
    e['bui_m2'] = e.bui_sum * FT2_TO_M2
    geo = gpd.read_file(paths['event_bui'], columns=['id','ig_year','mx_grw_km2'])
    geo = geo.merge(e[['id','bui_m2']], on='id', validate='one_to_one').to_crs(5070)
    if len(geo) != len(e):
        raise ValueError(f'Event geometry match incomplete: {len(geo)} of {len(e)}')
    geo = geo[geo.ig_year.between(2001,2024) & geo.mx_grw_km2.gt(0)].copy()
    # Original map locates each fitted fire at its largest daily polygon.
    # Use the maximum recorded daily burned area to identify that polygon.
    est = estimates[estimates.estimate.notna() & estimates.ig_year.between(2001,2024)].copy()
    dids = est.largest_did.astype(str).tolist()
    chunks = []
    for start in range(0,len(dids),250):
        keys = ','.join("'"+s.replace("'","''")+"'" for s in dids[start:start+250])
        chunks.append(gpd.read_file(paths['daily_bui'], columns=['id','did'], where=f'did IN ({keys})'))
    if not chunks:
        raise ValueError('No estimable fires for bottom panels')
    daily = gpd.GeoDataFrame(pd.concat(chunks,ignore_index=True),crs=chunks[0].crs)
    daily['did'] = daily.did.astype(str)
    est['largest_did'] = est.largest_did.astype(str)
    fitted = daily.merge(est, left_on=['id','did'], right_on=['id','largest_did'],validate='one_to_one').to_crs(5070)
    if len(fitted)!=len(est):
        raise ValueError(f'Daily geometry match incomplete: {len(fitted)} of {len(est)}')
    for g in [geo,fitted]:
        if g.geometry.is_empty.any() or g.geometry.isna().any():
            raise ValueError('Missing map geometry')
        centers = g.geometry.centroid
        g['x_proj'],g['y_proj'] = centers.x,centers.y
        ll = centers.to_crs(4326)
        g['lon'],g['lat'] = ll.x,ll.y
    return geo,fitted


def split(g):
    return [g[g.ig_year.between(*p)].copy() for p in PERIODS]


def smooth(g, col, grid, weight):
    return np.exp(-.5*((grid[:,None]-g[col].to_numpy()[None,:])/BANDWIDTH)**2) @ np.asarray(weight,float)


def curves(parts, xgrid, ygrid, bottom=False):
    result=[]
    for g in parts:
        axes=[]
        for col,grid in [('x_proj',xgrid),('y_proj',ygrid)]:
            if bottom:
                arr=[]
                for c in CLASSES:
                    h=g[g.wui_class.eq(c)]
                    arr.append(smooth(h,col,grid,h.estimate.abs()))
                axes.append(np.array(arr))
            else:
                axes.append(smooth(g,col,grid,g.bui_m2)[None,:])
        result.append(axes)
    scale=max(float(a.sum(axis=0).max()) for r in result for a in r)
    return [[a/max(scale,1e-12) for a in r] for r in result]


def plot(geo, fitted, states, path):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'svg.fonttype':'none'})
    top, bottom = split(geo),split(fitted[fitted.wui_class.isin(CLASSES)])
    if any(len(g)==0 for g in top+bottom):
        raise ValueError('No observations in one comparison period')
    xmin,ymin,xmax,ymax=states.total_bounds
    dx,dy=.02*(xmax-xmin),.02*(ymax-ymin)
    xmin,xmax,ymin,ymax=xmin-dx,xmax+dx,ymin-dy,ymax+dy
    xgrid,ygrid=np.linspace(xmin,xmax,250),np.linspace(ymin,ymax,250)
    top_curves=curves(top,xgrid,ygrid)
    bot_curves=curves(bottom,xgrid,ygrid,True)
    mu,sd=geo.bui_m2.mean(),geo.bui_m2.std(ddof=0)
    bui_breaks=mu+sd*np.array([.5,1.5,2.5])
    vmax=max(1,float(geo.mx_grw_km2.quantile(.99)))
    norm=LogNorm(.2,vmax)
    fig=plt.figure(figsize=(15.5,13.7))
    gs=fig.add_gridspec(2,3,width_ratios=[1,1,.25],hspace=.11,wspace=.08,left=.06,right=.98,top=.93,bottom=.07)
    fig.suptitle('Geographic shifts in wildfire acceleration',fontsize=21,fontweight='bold',y=.98)
    # Approximate geographic tick labels along central reference lines.
    corner=gpd.GeoSeries(gpd.points_from_xy([xmin,xmax,xmin,xmax],[ymin,ymin,ymax,ymax]),crs=5070).to_crs(4326)
    lon0=(corner.x.min()+corner.x.max())/2; lat0=(corner.y.min()+corner.y.max())/2
    lons=np.arange(-125,-99,5); lats=np.arange(30,51,5)
    xt=gpd.GeoSeries(gpd.points_from_xy(lons,np.full(len(lons),lat0)),crs=4326).to_crs(5070).x
    yt=gpd.GeoSeries(gpd.points_from_xy(np.full(len(lats),lon0),lats),crs=4326).to_crs(5070).y
    land=states.dissolve()
    for r,parts,cs in [(0,top,top_curves),(1,bottom,bot_curves)]:
        for c,g in enumerate(parts):
            ax=fig.add_subplot(gs[r,c]); div=make_axes_locatable(ax)
            ay=div.append_axes('right',size='14%',pad=0,sharey=ax)
            axx=div.append_axes('bottom',size='14%',pad=0,sharex=ax)
            ax.set_facecolor('#E8EEF2')
            land.plot(ax=ax,color='#F5F2EC',edgecolor='#333333',linewidth=.8)
            states.boundary.plot(ax=ax,color='#5A5A5A',linewidth=.6)
            ax.set(xlim=(xmin,xmax),ylim=(ymin,ymax),aspect='equal')
            ax.tick_params(axis='x',bottom=False,labelbottom=False)
            ax.set_yticks(yt, [f'{v}°N' for v in lats]); ax.set_ylim(ymin,ymax)
            ax.tick_params(axis='y',left=c==0,labelleft=c==0,labelsize=12)
            if r==0: ax.set_title(PERIOD_LABELS[c],fontsize=19,fontweight='bold',pad=7)
            ax.text(.025,.975,'abcd'[r*2+c],transform=ax.transAxes,va='top',fontsize=20,fontweight='bold')
            if r==0:
                g=g.assign(size=BUI_SIZES[np.digitize(g.bui_m2,bui_breaks)]).sort_values('size')
                ax.scatter(g.x_proj,g.y_proj,c=g.mx_grw_km2.clip(.2,vmax),norm=norm,cmap='plasma_r',s=g['size'],edgecolor='black',linewidth=.22,alpha=.88,zorder=5)
                txt=f'n = {len(g):,} fires\nmedian max growth = {g.mx_grw_km2.median():.1f} km²/day'
                colors=['#E8A33D']; total=f'Σ BUI = {g.bui_m2.sum()/1e6:.1f} M m²'
            else:
                g=g.assign(size=EFFECT_SIZES[np.digitize(g.estimate.abs(),EFFECT_BREAKS)]).sort_values('size')
                for marker,mask in [('o',g.estimate.ge(0)),('v',g.estimate.lt(0))]:
                    h=g[mask]
                    ax.scatter(h.x_proj,h.y_proj,c=h.wui_class.map(PALETTE),s=h['size'],marker=marker,edgecolor='black',linewidth=.25,alpha=.9,zorder=5)
                txt=f'n = {len(g):,} fires\nmean difference = {g.estimate.mean():+.2f} km²/day\n{g.estimate.gt(0).mean()*100:.0f}% positive'
                colors=list(PALETTE.values()); total=f'Σ |difference| = {g.estimate.abs().sum():,.0f} km²/day'
            ax.text(.018,.022,txt,transform=ax.transAxes,va='bottom',fontsize=11,zorder=8,bbox=dict(facecolor='white',edgecolor='#888',boxstyle='round,pad=.3',alpha=.92))
            for marginal,grid,arr,orient in [(axx,xgrid,cs[c][0],'x'),(ay,ygrid,cs[c][1],'y')]:
                cumulative=np.zeros(len(grid))
                for v,color in zip(arr,colors):
                    if orient=='x': marginal.fill_between(grid,cumulative,cumulative+v,color=color,alpha=.85,linewidth=0)
                    else: marginal.fill_betweenx(grid,cumulative,cumulative+v,color=color,alpha=.85,linewidth=0)
                    cumulative+=v
                if c==1:
                    previous=cs[0][0 if orient=='x' else 1].sum(axis=0)
                    if orient=='x': marginal.plot(grid,previous,'k--',lw=1.3)
                    else: marginal.plot(previous,grid,'k--',lw=1.3)
                marginal.spines[:].set_visible(False)
                if orient=='x':
                    marginal.set_ylim(0,1.09); marginal.set_yticks([])
                    marginal.set_xticks(xt,[f'{abs(v)}°W' for v in lons]); marginal.set_xlim(xmin,xmax)
                    marginal.tick_params(axis='x',bottom=r==1,labelbottom=r==1,labelsize=12)
                else:
                    marginal.set_xlim(0,1.09); marginal.set_xticks([])
                    marginal.tick_params(axis='y',left=False,labelleft=False)
            ax.text(.975,.965,total,transform=ax.transAxes,ha='right',va='top',fontsize=11,fontweight='bold',bbox=dict(facecolor='white',edgecolor='none',alpha=.85),zorder=10)
            if c==0: axx.set_ylabel('BUI-weighted\ndensity' if r==0 else '|Difference|-weighted\ndensity',fontsize=11,rotation=0,ha='right',va='center')
    # Compact shared legends preserve original visual hierarchy.
    ax=fig.add_subplot(gs[0,2]); ax.axis('off')
    ca=ax.inset_axes([.12,.68,.20,.29]); cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap='plasma_r'),cax=ca)
    cb.set_label('Maximum daily growth\n(km²/day)',fontsize=11,fontweight='bold')
    ticks=[v for v in [.2,1,10,100] if v<vmax]+[vmax]
    cb.set_ticks(ticks,labels=[f'{v:g}' for v in ticks[:-1]]+[f'{vmax:.0f}+'])
    ax.text(.04,.58,'BUI exposure\n(SD from mean)',fontweight='bold',fontsize=12,transform=ax.transAxes)
    for i,(size,label) in enumerate(zip(BUI_SIZES,['<0.5 SD','0.5–1.5 SD','1.5–2.5 SD','≥2.5 SD'])):
        y=.48-i*.095; ax.scatter(.17,y,s=size*1.45,c='#888',edgecolors='black',linewidths=.4,transform=ax.transAxes); ax.text(.35,y,label,va='center',transform=ax.transAxes,fontsize=12)
    ax=fig.add_subplot(gs[1,2]); ax.axis('off')
    handles=[Patch(facecolor=PALETTE[k],edgecolor='black',linewidth=.3,label=CLASSES[k]) for k in CLASSES]
    leg=ax.legend(handles=handles,loc='upper left',bbox_to_anchor=(0,1),title='WUI type',frameon=False,fontsize=11,title_fontsize=13); ax.add_artist(leg)
    ax.text(.02,.57,'|Growth difference|\n(km²/day)',fontweight='bold',fontsize=13,transform=ax.transAxes)
    for i,(size,label) in enumerate(zip(EFFECT_SIZES,['<2.5','2.5–5','5–15','15–25','25–40','≥40'])):
        y=.49-i*.052; ax.scatter(.16,y,s=size*1.15,c='#888',edgecolors='black',linewidths=.4,transform=ax.transAxes); ax.text(.34,y,label,va='center',transform=ax.transAxes,fontsize=12)
    ax.legend(handles=[Line2D([],[],marker=m,color='none',markerfacecolor='#888',markeredgecolor='black',label=l,markersize=8) for m,l in [('o','Positive'),('v','Negative')]],loc='lower left',bbox_to_anchor=(0,.02),frameon=False,fontsize=12,title='Growth difference')
    path.parent.mkdir(parents=True,exist_ok=True)
    save(fig,path)


def spatial_summary(geo, fitted, model):
    rows=[]
    for name,data,col in [('Event BUI',geo,'bui_m2'),('Fire contrast magnitude',fitted[fitted.wui_class.isin(CLASSES)],'estimate')]:
        for label,g in zip(PERIOD_LABELS,split(data)):
            w=g[col].abs()
            if w.sum()>0:
                rows.append(dict(model=model,metric=name,period=label,fires=len(g),total=w.sum(),weighted_lat=np.average(g.lat,weights=w),weighted_lon=np.average(g.lon,weights=w),weighted_x=np.average(g.x_proj,weights=w),weighted_y=np.average(g.y_proj,weights=w)))
    return rows


def make_maps(estimates, input_file, states_path, out):
    paths=load_inputs(input_file)
    if not states_path.exists():
        from urllib.request import urlretrieve
        states_path.parent.mkdir(parents=True,exist_ok=True)
        urlretrieve('https://www2.census.gov/geo/tiger/TIGER2023/STATE/tl_2023_us_state.zip', states_path)
    states=gpd.read_file(states_path)
    name=next(c for c in ['NAME','name','STATE_NAME','State_Name'] if c in states)
    states=states[states[name].isin(WEST)].to_crs(5070)
    geo,fitted=load_map_data(estimates,paths)
    strict=fitted[fitted.eligible.astype(bool)].copy()
    if 'pooled_adjusted_estimate' not in strict or strict.pooled_adjusted_estimate.isna().any():
        raise ValueError('Missing pooled-adjusted estimates; run python figure5.py first.')
    adjusted = strict.assign(estimate=strict.pooled_adjusted_estimate)
    # Use the broader sample in the main map and the pooled-adjusted strict
    # sample in the supplement. Retain the strict IPW map as a diagnostic.
    figures = Path('results/figures')
    maps = [
        ('Figure 5: original eligibility', fitted, figures/'Fig05_geographic_shift'),
        ('Figure S14: strict eligibility, pooled adjustment', adjusted, figures/'FigS14_geographic_shift'),
        ('Diagnostic: strict eligibility, individual IPW', strict, out/'Fig05_strict_eligibility'),
    ]
    # Keep every estimate and the point data for the mapped specifications.
    for label,g in [('event_points',geo),('fire_points',fitted)]:
        pd.DataFrame(g.drop(columns='geometry')).to_csv(out/f'{label}.csv',index=False)
    rows = []
    for label, points, path in maps:
        plot(geo,points,states,path)
        rows.extend(spatial_summary(geo,points,label))
        print(f'Saved {label}: {path}.{{png,svg}}',flush=True)
    pd.DataFrame(rows).to_csv(out/'geographic_summary.csv',index=False)
