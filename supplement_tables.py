"""Assemble supplementary Tables S1–S8 from completed analysis outputs.

Run from the repository root: python supplement_tables.py
Requires python-docx in addition to the analysis environment.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from src.data import ANALYSIS, DAILY, CONFS, WEATHER, VEG, AGE, prepare, load_csv, offset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables', type=Path, default=Path('results/tables'))
    parser.add_argument('--data', type=Path, default=ANALYSIS)
    parser.add_argument('--history', type=Path, default=DAILY)
    parser.add_argument('--out', type=Path, default=Path('results/manuscript_tables'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    def read(name):
        return pd.read_csv(args.tables / (name + '.csv'))

    meta = json.loads((args.tables / 'run_metadata.json').read_text())
    audit = json.loads((args.tables / 'data_audit.json').read_text())
    # Confirm that summary statistics use exactly the archive underlying the saved models.
    with args.data.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != meta['input_sha256']:
        raise ValueError('Analysis archive differs from the archive recorded in run_metadata.json')
    settings = meta['args']
    full = prepare(args.data, threshold=settings['threshold'],
                   source_units=settings['source_units'], legacy=settings['legacy'])
    a = full[full.agreement].copy()
    assert len(a) == audit['analysis_rows'] and a.id.nunique() == audit['analysis_fires']
    assert int(a.treated.sum()) == audit['treated_rows']
    threshold = settings['threshold']
    cap = audit['growth_cap_km2']
    nboot = settings['bootstrap']

    # Simple portrait tables, matching the manuscript's Times New Roman styling.
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.left_margin = sec.right_margin = Inches(.75)
    sec.top_margin = sec.bottom_margin = Inches(.75)
    sec.footer_distance = Inches(.35)
    normal = doc.styles['Normal']
    normal.font.name = 'Times New Roman'
    normal.font.size = Pt(10)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.04
    for name in ['Title', 'Heading 1', 'Heading 2']:
        doc.styles[name].font.name = 'Times New Roman'
        doc.styles[name].font.color.rgb = None
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    field = OxmlElement('w:fldSimple'); field.set(qn('w:instr'), 'PAGE')
    footer._p.append(field)
    exports = {}
    captions = []
    current = None

    def fmt(x, digits=2):
        return '—' if pd.isna(x) else f'{x:,.{digits}f}'.replace('-', '−')

    def integer(x):
        return fmt(x, 0)

    def prob(x):
        if pd.isna(x): return '—'
        if x < .001: return '<0.001'
        return f'{x:.3f}'

    def ci(lo, hi, digits=2):
        return '—' if pd.isna(lo) or pd.isna(hi) else f'{fmt(lo,digits)} to {fmt(hi,digits)}'

    def est_rows(d, labels=None, n_label='Fire-days'):
        if labels is None:
            labels = d.label
        return pd.DataFrame({'Specification': list(labels), n_label: d.n.map(integer).tolist(),
                             'Fires': d.fires.map(integer).tolist(),
                             'Estimate': d.estimate.map(fmt).tolist(),
                             '95% CI': [ci(l,h) for l,h in zip(d.ci_lo,d.ci_hi)],
                             'P': d.p.map(prob).tolist()})

    def caption(number, title, description, continued=False):
        nonlocal current
        if current is not None:
            doc.add_page_break()
        current = number
        p = doc.add_paragraph()
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(7)
        p.add_run(f'Table S{number}. {title}' + (' (continued)' if continued else '') + '. ').bold = True
        p.add_run(description)
        if not continued:
            captions.append(f'Table S{number}. {title}. {description}')

    def note(text):
        p = doc.add_paragraph(text)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.space_before = Pt(2)
        for r in p.runs: r.font.size = Pt(9)

    def panel(title, d, widths=None, bold_rows=()):
        # CSVs retain the same labels and displayed precision as the Word tables.
        if title:
            p = doc.add_paragraph()
            p.add_run(title).bold = True
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(7)
            p.paragraph_format.space_after = Pt(3)
        d = d.reset_index(drop=True)
        export = d.copy(); export.insert(0, 'Panel', title)
        exports.setdefault(current, []).append(export)
        t = doc.add_table(rows=1, cols=len(d.columns))
        t.autofit = False
        if widths is None: widths = [2.35, .65, .55, .75, 1.75, .95]
        assert len(widths) == len(d.columns) and abs(sum(widths)-7) < .01
        for c, w in zip(t.columns, widths): c.width = Inches(w)
        for i, values in enumerate([d.columns.tolist()] + d.values.tolist()):
            row = t.rows[0] if i == 0 else t.add_row()
            pr = row._tr.get_or_add_trPr()
            pr.append(OxmlElement('w:cantSplit'))
            if i == 0: pr.append(OxmlElement('w:tblHeader'))
            for j, (cell, val, w) in enumerate(zip(row.cells, values, widths)):
                cell.width = Inches(w)
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.line_spacing = 1.0
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 or i == 0 else WD_ALIGN_PARAGRAPH.RIGHT
                r = p.add_run(str(val)); r.font.name = 'Times New Roman'; r.font.size = Pt(9)
                r.bold = i == 0 or (i-1) in bold_rows
                if i == 0 or i == len(d):
                    borders = OxmlElement('w:tcBorders')
                    edge = OxmlElement('w:bottom'); edge.set(qn('w:val'), 'single'); edge.set(qn('w:sz'), '5'); edge.set(qn('w:color'), '222222'); borders.append(edge)
                    if i == 0:
                        edge = OxmlElement('w:top'); edge.set(qn('w:val'), 'single'); edge.set(qn('w:sz'), '8'); edge.set(qn('w:color'), '222222'); borders.append(edge)
                    cell._tc.get_or_add_tcPr().append(borders)
        doc.add_paragraph().paragraph_format.space_after = Pt(0)

    # S1. Binary results and relative effects, including overlap/balance diagnostics.
    b = read('Fig03_binary_growth'); r = read('relative_growth_bootstrap').set_index('label').loc[b.label].reset_index()
    bb = read('binary_covariate_balance')
    max_smd = bb.groupby('group').smd_after.apply(lambda x: x.abs().max())
    caption(1, 'Building-associated differences in daily fire growth',
            f'Inverse probability-weighted, covariate-adjusted fire fixed-effects estimates comparing BUI ≥{threshold:g} m² with BUI below that threshold. Estimates and cluster-robust confidence intervals (CI) are in km²/day (Fig. 3).')
    s1 = est_rows(b).rename(columns={'Specification':'WUI class'})
    s1.insert(3, 'Mixed fires', b.mixed_fires.map(integer))
    panel('A. Adjusted growth differences', s1, [1.65,.75,.65,.75,.70,1.75,.75], bold_rows=[0])
    # Widths above total 7 inches.
    panel('B. Relative growth differences and weight diagnostics', pd.DataFrame({
        'WUI class':b.label, 'Exposed days':b.treated.map(integer), 'Unexposed days':b.controls.map(integer),
        'Baseline':b.baseline.map(fmt), 'Relative (%)':r.estimate.map(lambda x:fmt(x,1)),
        '95% CI (%)':[ci(l,h,1) for l,h in zip(r.ci_lo,r.ci_hi)],
        'Max |SMD|':b.label.map(max_smd).map(lambda x:fmt(x,3))
    }), [1.40,.85,.85,.65,.85,1.55,.85], bold_rows=[0])
    note(f'Mixed fires contain both exposed and unexposed days within the analytical group. Baseline = weighted mean growth on unexposed days (km²/day). Relative difference = 100 × estimate / baseline; CIs use {nboot} fire-cluster bootstrap draws conditional on fitted weights. Max |SMD| is the largest post-weighting absolute standardized mean difference among reported covariates (Fig. S5).')

    # S2. Primary positive-dose slopes, observed dose support and GPS diagnostics.
    d = read('dose_summary'); retained = read('dose_sample_retention'); db = read('dose_balance')
    max_r = db.groupby('label').r_after.apply(lambda x:x.abs().max())
    caption(2, 'Continuous building-exposure dose-response',
            f'Generalized propensity score (GPS)-weighted linear slopes among fire-days with positive BUI at or below the pooled 95th percentile ({retained.dose_cap_m2.iloc[0]:,.2f} m²). Slopes are changes in predicted daily growth (km²/day) per additional 1,000 m² of BUI; CIs use cluster-robust standard errors and normal critical values (Fig. 4).')
    panel('A. Primary GPS-weighted slopes', pd.DataFrame({
        'WUI class':d.label, 'Fire-days':d.n.map(integer), 'Fires':d.fires.map(integer),
        'Slope':d.slope_per_1000_m2.map(lambda x:fmt(x,3)), 'SE':d.se.map(lambda x:fmt(x,3)),
        '95% CI':[ci(x-1.95996398454*s,x+1.95996398454*s,3) for x,s in zip(d.slope_per_1000_m2,d.se)],
        'P':d.p.map(prob)}), [1.45,.65,.65,.65,.65,1.65,1.3], bold_rows=[0])
    panel('B. Exposure support and balance', pd.DataFrame({
        'WUI class':d.label, 'Positive days':retained.positive_days.map(integer), 'Retained days':retained.retained.map(integer),
        'Min BUI (m²)':d.min_bui_m2.map(lambda x:fmt(x,1)), 'Max BUI (m²)':d.max_bui_m2.map(lambda x:fmt(x,1)),
        'Max |r|':d.label.map(max_r).map(lambda x:fmt(x,3)), 'Capped weights':d.weights_capped.map(integer)}), [1.40,.85,.85,1.0,1.0,.85,1.05], bold_rows=[0])
    note('Max |r| is the largest absolute dose–covariate correlation after weighting (Fig. S6). Forest and shrub interface retain covariate imbalance above 0.10; estimates for these small groups should be interpreted cautiously. Predictions are restricted to observed positive-dose support, not contrasts with zero exposure.')
    panel('C. Alternative GPS-weighted within-fire slopes', pd.DataFrame({
        'WUI class':d.label,'Fire-days':d.n.map(integer),'Fires':d.fires.map(integer),
        'Slope':d.within_fire_estimate.map(lambda x:fmt(x,3)),
        '95% CI':[ci(l,h,3) for l,h in zip(d.within_fire_ci_lo,d.within_fire_ci_hi)],'P':d.within_fire_p.map(prob)}), [1.60,.70,.65,.75,2.0,1.3])
    note('The shrub interface within-fire model is not estimable because of insufficient residual degrees of freedom (—). Progression-adjusted unweighted within-fire slopes are in Table S7K.')

    # S3. Recompute exact pre-imputation descriptive statistics from the matching archive.
    history = load_csv(args.history)
    history['prior_growth_raw'] = offset(history, ['dy_ar_km2'], -1).dy_ar_km2
    a = a.merge(history[['id','date','prior_growth_raw']], on=['id','date'], how='left', validate='one_to_one')
    descriptions = {'prior_growth_raw':'Prior calendar-day growth (uncapped)', 'temp_max':'Maximum 2-m temperature','temp_min':'Minimum 2-m temperature','wind_max':'Maximum 10-m wind speed','gust_max':'Maximum 10-m wind gust','precip_sum':'Total precipitation','vpd_max':'Maximum vapor pressure deficit', 'grass_cove':'Mean grass cover','shrub_cove':'Mean shrub cover','tree_cover':'Mean tree cover','slope_mean':'Mean slope','growth':'Daily growth (capped)','growth_raw':'Daily growth (uncapped)','bui_m2':'Daily building overlap','prior_area':'Starting cumulative burned area','sqrt_growth':'Change in square-root area (capped)','sqrt_prior_area':'Square-root starting area'}
    units = {'prior_growth_raw':'km²/day', 'temp_max':'°C','temp_min':'°C','wind_max':'km/h*','gust_max':'km/h*','precip_sum':'mm','vpd_max':'kPa','grass_cove':'%','shrub_cove':'%','tree_cover':'%','slope_mean':'°','growth':'km²/day','growth_raw':'km²/day','bui_m2':'m²','prior_area':'km²','sqrt_growth':'km/day','sqrt_prior_area':'km'}
    def summary_rows(keys):
        rows = []
        for key in keys:
            base = key.removesuffix('_lag1').removesuffix('_ma3')
            label = descriptions.get(base, key)
            if key.endswith('_lag1'): label += ', prior day'
            if key.endswith('_ma3'): label += ', 3-day mean'
            s = a[key].dropna()
            rows.append({'Variable':label, 'Units':units.get(base,'0/1'), 'Valid n':integer(len(s)), 'Missing n':integer(len(a)-len(s)),
                         'Mean (SD)':f'{fmt(s.mean())} ({fmt(s.std())})', 'Median [Q1, Q3]':f'{fmt(s.median())} [{fmt(s.quantile(.25))}, {fmt(s.quantile(.75))}]', 'Min–max':ci(s.min(),s.max())})
        return pd.DataFrame(rows)
    caption(3, 'Covariate definitions and summary statistics',
            f'Descriptive statistics before imputation in the primary cohort ({len(a):,} fire-days; {a.id.nunique():,} fires). Daily growth is capped at the 99.5th percentile of the full weather-enriched archive ({cap:.2f} km²/day). Weather lags and moving averages use exact calendar dates.')
    panel('A. Meteorological covariates', summary_rows([v for x in WEATHER for v in (x,x+'_lag1',x+'_ma3')]), [2.10,.5,.62,.60,1.02,1.24,.92])
    note('Source: Open-Meteo Historical Weather API. Moving averages include available values from the focal day and previous two calendar days. *Wind and gust units are provisionally labeled km/h (API default; the original acquisition script did not explicitly set wind units or save response unit metadata). Confirm against source metadata before submission; values have not been rescaled.')
    caption(3, 'Covariate definitions and summary statistics', 'Vegetation, terrain, fire age, outcome and exposure.', continued=True)
    descriptions.update(dict(zip(AGE,['Fire age 0–6 days','Fire age 7–13 days','Fire age 14–29 days','Fire age 30–59 days','Fire age ≥60 days'])))
    panel('B. Vegetation, terrain and fire-age covariates',summary_rows(VEG+['slope_mean']+AGE),[2.10,.5,.62,.60,1.02,1.24,.92])
    panel('C. Outcomes and exposure',summary_rows(['growth','growth_raw','bui_m2']),[2.10,.5,.62,.60,1.02,1.24,.92])
    panel('D. Additional progression variables',summary_rows(['prior_area','prior_growth_raw','sqrt_prior_area','sqrt_growth']),[2.10,.5,.62,.60,1.02,1.24,.92])
    note('Vegetation: Copernicus fractional land cover; slope: LANDFIRE 2020; age and growth: FIRED. Age indicators are binary; their means are proportions. BUI: HISDAC-US (converted from ft² to m²). Models include 27 base covariates and corresponding missingness indicators; the source archive has no prior-day observation for some dates. Progression tests additionally use transforms of starting area and prior growth; exact history-eligible sample sizes are in Table S7.')

    # S4. Response-function comparison (not cross-validation of propensity estimation).
    cv = read('dose_model_comparison').pivot(index='label',columns='degree',values='weighted_rmse').loc[d.label]
    caption(4, 'Cross-validated comparison of dose-response model complexity',
            'Mean held-out-fold weighted RMSE (km²/day) from five-fold cross-validation assigning whole fires to folds, conditional on the fitted GPS weights. Lower RMSE indicates better prediction. Relative change is 100 × (linear RMSE − cubic RMSE) / linear RMSE; positive values indicate improvement.')
    panel('',pd.DataFrame({'WUI class':d.label,'Fire-days':d.n.map(integer),'Linear':cv[1].map(lambda x:fmt(x,3)).values,'Quadratic':cv[2].map(lambda x:fmt(x,3)).values,'Cubic':cv[3].map(lambda x:fmt(x,3)).values,'Cubic vs linear (%)':(100*(cv[1]-cv[3])/cv[1]).map(fmt).values,'Selected model':'Linear'}),[1.45,.75,.80,.85,.85,1.25,1.05])
    note('Minor improvements for grass intermix and grass interface do not materially improve prediction; the linear response was retained for interpretability and parsimony.')

    # S5. Threshold sensitivity with number of informative fires and weight support.
    th = read('threshold_sensitivity')
    caption(5, 'Sensitivity to the binary BUI exposure threshold',
            f'IPW and covariate-adjusted fire fixed-effects estimates across eight thresholds, all using the same {len(a):,} fire-days and {a.id.nunique():,} fires. Any exposure means BUI >0; other rows use BUI ≥ threshold. Estimates and cluster-robust CIs are in km²/day (Fig. S8C).')
    labels = ['Any positive','10','50','100 (primary)','250','500','1,000','5,000']
    panel('',pd.DataFrame({'BUI threshold (m²)':labels,'Exposed days':th.treated.map(integer),'Mixed fires':th.mixed_fires.map(integer),
        'Estimate':th.estimate.map(fmt),'95% CI':[ci(l,h) for l,h in zip(th.ci_lo,th.ci_hi)],'Outside PS bounds':th.ps_outside.map(integer),'ESS':th.ess.map(integer)}),[1.40,.85,.75,.75,1.35,1.05,.85],bold_rows=[3])
    note('All P <0.001. Outside PS bounds = number of estimated probabilities outside [0.01, 0.99] before clipping; ESS = effective sample size of the normalized weights. High thresholds have fewer mixed-treatment fires and weaker support, limiting comparison of coefficients across thresholds.')

    # S6. Model specification, confounding, origin and falsification.
    o=read('origin_and_ablation'); g=read('growth_cap_sensitivity'); u=read('unmeasured_confounding'); v=read('observed_covariate_deletion'); inter=read('configuration_interaction')
    caption(6,'Sensitivity to model specification and confounding','Adjusted growth differences and cluster-robust CIs are in km²/day unless indicated otherwise. Models retain fire fixed effects.')
    panel('A. Sequential covariate adjustment (Fig. S8D)',est_rows(o.iloc[3:],['Fire fixed effects only','+ Fire age','+ Vegetation and terrain','+ Weather']),[2.25,.75,.65,.75,1.70,.90])
    panel('B. Robustness values (Fig. S2)',pd.DataFrame({'Model':u.model,'Fire-days':u.n.map(integer),'Estimate':u.estimate.map(fmt),'95% CI':[ci(l,h) for l,h in zip(u.ci_lo,u.ci_hi)],'RV zero (%)':(100*u.rv_zero).map(lambda x:fmt(x,1)),'RV half (%)':(100*u.rv_half).map(lambda x:fmt(x,1))}),[2.1,.75,.75,1.55,.95,.9])
    note('RV is the equal partial R² needed in both exposure and growth to eliminate (zero) or halve (half) the coefficient, conditional on fitted weights and fixed effects. These are point-estimate sensitivity measures, not cluster-robust significance thresholds.')
    vb=v[v.block.isin(['Fire age','Vegetation','Slope','All weather','Starting size and prior growth'])]
    panel('B (continued). Observed covariate-block benchmarks',pd.DataFrame({'Model / omitted block':vb.model+' / '+vb.block,'Exposure R² (%)':(100*vb.partial_r2_treatment).map(lambda x:fmt(x,3)),'Growth R² (%)':(100*vb.partial_r2_outcome).map(lambda x:fmt(x,3)),'Estimate without block':vb.estimate_without_block_fixed_weights.map(fmt),'Change':vb.change_from_full.map(fmt)}),[3.0,1.0,1.0,1.15,.85])
    note('Block deletion holds fitted weights fixed. Partial R² values condition on the remaining covariates and fire fixed effects. Individual weather-variable deletions are available in observed_covariate_deletion.csv.')
    caption(6,'Sensitivity to model specification and confounding','Alternative growth caps, origin, cohort definition, WUI configuration and falsification diagnostics.',continued=True)
    panel('C. Alternative growth caps',est_rows(g,['Full-archive 99.5th percentile','Cap at 31.8 km²/day','Cohort 99.5th percentile','Uncapped']),[2.25,.75,.65,.75,1.70,.90])
    note('Full-archive and cohort 99.5th percentiles: '+fmt(g.cap_km2.iloc[0])+' and '+fmt(g.cap_km2.iloc[2])+' km²/day, respectively. Cap alternatives change the outcome, not treatment assignment.')
    panel('D. Fire origin and cohort definition (Fig. S4)',est_rows(o.iloc[:3],['Initially wildland','Initially WUI or BUI','Same-day WUI and BUI at least once']),[2.25,.75,.65,.75,1.70,.90])
    panel('E. Intermix–interface interaction',est_rows(inter),[2.25,.75,.65,.75,1.70,.90])
    note('Interaction uses only fire-days assigned a WUI class. Origin groups are fitted separately; no formal comparison of their coefficients is reported.')
    p=read('wildland_placebo'); perm=read('permutation_diagnostic').permuted_estimate
    panel('F. Falsification diagnostics (Fig. S12)',est_rows(p,['Wildland placebo']),[2.25,.75,.65,.75,1.70,.90])
    obs=b.estimate.iloc[0]; exceed=int((perm.abs()>=abs(obs)).sum())
    panel('',pd.DataFrame([{'Permutations':integer(len(perm)),'Mean':fmt(perm.mean(),3),'Central 95% range':ci(*perm.quantile([.025,.975]),3),'Observed estimate':fmt(obs,3),'|Estimate| ≥ observed':integer(exceed)}]),[1.25,1.0,2.15,1.3,1.3])
    note('The permutation distribution is conditional on the fitted weights. Its central 95% range is not a confidence interval. Neither diagnostic establishes exchangeability of actual exposure.')

    # S7. Selected core temporal checks, matching the figures and supplement text.
    t=read('timing_sensitivity'); traj=read('first_encounter_trajectory'); f=read('flexible_encounter_models'); e=read('encounter_models'); tr=read('encounter_transitions'); geo=read('geometry_sensitivity'); wd=read('within_fire_dose_sensitivity')
    f=f[(f.cohort=='Original WUI/BUI cohort')&(f.configuration=='All')&(f.estimator=='IPW-FE')]
    e=e[(e.cohort=='original WUI/BUI cohort')&(e.estimator=='IPW-FE')&(e.model=='prior size + growth')&(e.outcome=='growth')&(e.definition=='threshold')]
    caption(7,'Temporal ordering and prior fire progression','Adjusted growth differences are in km²/day unless otherwise stated; CIs are fire-cluster robust. Exposure offsets refer to exact calendar days relative to the growth observation. Selected core models are shown; complete specifications are in the repository CSV files.')
    panel('A. Exposure timing on matched samples',est_rows(t.iloc[:13]),[2.25,.75,.65,.75,1.70,.90])
    note('The first eight rows pair each shifted exposure with the corresponding same-day model. The next five rows use a single common all-offset sample. Future exposure can reflect growth toward development; lagged exposure can reflect persistence as well as carryover.')
    z=traj[(traj.cohort=='original WUI/BUI cohort')&(traj.definition=='any')&(traj.window_end==0)&(traj.model=='original controls')].sort_values('event_day')
    panel('B. First positive BUI encounter (Fig. S7A)',est_rows(z,[f'Day {int(x):+d}' if x else 'Encounter day' for x in z.event_day]),[2.25,.75,.65,.75,1.70,.90])
    last=z.iloc[-1]
    note(f'Complete day −3 to day 0 window; day −3 is the reference. Encounter-day growth relative to day −1: {fmt(last.vs_day_minus1_estimate)} (95% CI: {ci(last.vs_day_minus1_ci_lo,last.vs_day_minus1_ci_hi)}; P {prob(last.vs_day_minus1_p)}). The trajectory describes timing, not a causal event-study effect.')
    caption(7,'Temporal ordering and prior fire progression','First-encounter risk-set comparisons.',continued=True)
    z=f[f.test.str.contains('First encounter') & f.model.isin(['Original controls','Spline progression'])]
    rows=[]
    for test,sub in z.groupby('test',sort=False):
        s=sub.set_index('model'); raw=s.loc['Original controls']; adj=s.loc['Spline progression']
        label=test.replace('any: ','Any: ').replace('threshold: ','Threshold: ').replace('First encounter ','').replace(' (strict pre)',' (pre-exposure)').replace(' (pre-exposure history)',' (pre-history)').replace(' (add encounter-day history)',' (incl. encounter history)')
        rows.append({'Specification':label,'Fire-days':integer(adj.n),'Fires':integer(adj.fires),'Original controls [95% CI]':fmt(raw.estimate)+' ['+ci(raw.ci_lo,raw.ci_hi)+']','Splines [95% CI]':fmt(adj.estimate)+' ['+ci(adj.ci_lo,adj.ci_hi)+']'})
    panel('C. First-encounter timing comparisons (Fig. S7C)',pd.DataFrame(rows),[2.25,.75,.65,1.675,1.675])
    note('Any = first positive BUI; threshold = first BUI ≥100 m². Pre-exposure comparisons exclude days after previous exposure. The original and spline estimates are compared on identical samples within each risk set, not across risk sets.')
    caption(7,'Temporal ordering and prior fire progression','Contemporaneous and lagged exposure on the common progression-eligible sample.',continued=True)
    panel('D. Same-day exposure with alternative progression controls (Fig. S7B)',est_rows(f[f.test=='Same-day overlap'],f.loc[f.test=='Same-day overlap','model']),[2.25,.75,.65,.75,1.70,.90])
    for tag,test in [('E. Prior-day exposure controlling for pre-exposure progression','Prior-day overlap: pre-exposure history'),('F. Prior-day exposure controlling for encounter-day progression','Prior-day overlap: add encounter-day history')]:
        z=f[f.test==test]
        panel(tag+' (Fig. S7D)',est_rows(z,z.model),[2.25,.75,.65,.75,1.70,.90])
    note('All D–F models use 10,508 observations from 1,415 fires; original controls are refitted on that restricted sample. Including encounter-day history can condition on a potential mediator, but does not independently establish mediation.')
    caption(7,'Temporal ordering and prior fire progression','Exclusion of initial encounters and timing restrictions.',continued=True)
    panel('G. Exclusion of initial threshold encounters (Fig. S8A)',est_rows(e[e.test.isin(['Same-day overlap','Remove first threshold day','Remove first threshold day and next day','Only after first threshold day'])],['All consecutive days','Exclude first threshold day','Exclude first and following day','Only after first threshold day']),[2.25,.75,.65,.75,1.70,.90])
    panel('H. Alternative exposure timing restrictions',est_rows(t.iloc[13:]),[2.25,.75,.65,.75,1.70,.90])
    caption(7,'Temporal ordering and prior fire progression','Exposure transitions, alternative geometry and within-fire dose-response.',continued=True)
    z=tr[(tr.cohort=='original WUI/BUI cohort') & tr.model.isin(['original','prior size + growth'])]
    rows=[]
    for name,sub in z.groupby('contrast',sort=False):
        s=sub.set_index('model'); raw=s.loc['original']; adj=s.loc['prior size + growth']
        rows.append({'Specification':name,'Fire-days':integer(adj.n),'Fires':integer(adj.fires),'Original controls [95% CI]':fmt(raw.estimate)+' ['+ci(raw.ci_lo,raw.ci_hi)+']','Prior size/growth [95% CI]':fmt(adj.estimate)+' ['+ci(adj.ci_lo,adj.ci_hi)+']'})
    panel('I. Consecutive-day exposure transitions (Fig. S8B)',pd.DataFrame(rows),[2.25,.75,.65,1.675,1.675])
    note('00 = unexposed both days; 01 = entry; 10 = exit; 11 = continued exposure. Contrasts are adjusted within-fire regressions, not exposure effects identified after exit.')
    panel('J. Alternative growth geometry and starting fire size',est_rows(geo,['Same day: area growth, size','Same day: √area growth, size','Same day: area growth, size and prior growth','Prior day: area growth, size','Prior day: √area growth, size','Prior day: area growth, size and prior growth']),[2.25,.75,.65,.75,1.70,.90])
    note('Square-root area growth is in km/day, not linear fire-front velocity. Other outcomes are in km²/day.')
    panel('K. Within-fire dose-response (Fig. S10D)',est_rows(wd,wd.configuration+' / '+wd.model),[2.25,.75,.65,.75,1.70,.90])
    note('K: unweighted covariate-adjusted within-fire slopes in km²/day per additional 1,000 m² BUI among positive-dose days. Samples are matched within configuration.')

    # S8. Date agreement and timing sensitivity.
    path=args.tables/'date_validation'/'date_agreement_summary.csv'
    if not path.exists(): path=args.tables/'date_agreement_summary.csv'
    dates=pd.read_csv(path); burn=read('burn_date_sensitivity')
    caption(8,'Satellite-derived fire progression and temporal uncertainty','Agreement of FIRED dates with MTBS reported ignition dates and FEDS/VIIRS modal daily detection dates (Fig. S11). Signed differences follow the validation output conventions: FIRED minus MTBS, and FEDS minus FIRED. Absolute differences are in days; percentages report absolute agreement within the indicated interval.')
    def date_rows(z):
        return pd.DataFrame({'Matched subset':z.label.str.replace('agreement','WUI/BUI',regex=False),'n':z.n.map(integer),'Median signed':z.median_signed.map(integer),'Median absolute':z.median_absolute.map(integer),'Mean absolute':z.mean_absolute.map(fmt),'≤1 d (%)':(100*z.within_1_days).map(lambda x:fmt(x,1)),'≤2 d (%)':(100*z.within_2_days).map(lambda x:fmt(x,1)),'≤3 d (%)':(100*z.within_3_days).map(lambda x:fmt(x,1)),'≤7 d (%)':(100*z.within_7_days).map(lambda x:fmt(x,1))})
    panel('A. MTBS ignition-date agreement',date_rows(dates[dates.label.str.startswith('MTBS')]),[1.7,.65,.65,.65,.65,.675,.675,.675,.675])
    panel('B. FEDS/VIIRS daily-date agreement',date_rows(dates[dates.label.str.startswith('FEDS')]),[1.7,.65,.65,.65,.65,.675,.675,.675,.675])
    note('IoU = intersection over union. WUI/BUI subsets comprise events with both WUI and positive BUI at some point in the mapped archive. Major-growth days have within-fire growth percentile rank ≥0.80 and growth ≥1 km². Cross-product agreement is not exact burn-date validation; residual burning and spatial mismatches may contribute to disagreement.')
    caption(8,'Satellite-derived fire progression and temporal uncertainty','Sensitivity of adjusted growth differences (km²/day) to weather alignment and alternative timing definitions (Fig. S9).',continued=True)
    panel('C. Calendar-day weather alignment',est_rows(burn.iloc[:8]),[2.25,.75,.65,.75,1.70,.90])
    panel('D. Alternative fire initiation',est_rows(burn.iloc[11:13]),[2.25,.75,.65,.75,1.70,.90])
    panel('E. Minimum-growth restrictions',est_rows(burn.iloc[8:11],['Growth ≥0.25 km²','Growth ≥0.5 km²','Growth ≥1 km²']),[2.25,.75,.65,.75,1.70,.90])
    panel('F. Complete multi-day windows',est_rows(burn.iloc[13:],['2-day windows','3-day windows'],n_label='Windows'),[2.25,.75,.65,.75,1.70,.90])
    note('Weather shifts use observations from different mapped dates and locations, with matched unshifted samples. Minimum-growth restrictions condition on the outcome and are diagnostics rather than alternative causal estimates. Multi-day windows use mean daily growth and any threshold-exceeding day; their estimates need not equal the daily estimand.')

    for number, parts in exports.items():
        pd.concat(parts,ignore_index=True,sort=False).to_csv(args.out/f'Table_S{number}.csv',index=False)
    (args.out/'table_captions.txt').write_text('\n\n'.join(captions)+'\n',encoding='utf-8')
    doc.save(args.out/'Supplementary_Tables.docx')
    print(f'Wrote Tables S1–S8 to {args.out}')


if __name__ == '__main__':
    main()
