"""Post-score association models and coverage diagnostics, separate from training."""
from risk import *
import statsmodels.api as sm
import statsmodels.formula.api as smf
a=pd.read_parquet(R/'D3_analysis.parquet');b=pd.read_parquet(R/'D4_analysis.parquet')
d=b.dropna(subset=['event']).copy()
orrows=[];coef=[]
for s in ['risk','composition_score','raw_risk']:
    d['z_'+s]=(d[s]-d[s].mean())/d[s].std(ddof=0)
base='C(target) + C(LC) + length'
fits={'marginal':'z_risk','antigen':'z_risk + C(target)','background':'z_risk + '+base,
      'composition':'z_composition_score + '+base,'joint':'z_risk + z_composition_score + '+base,
      'raw_boundary':'z_raw_risk + '+base,'quadratic_length':'z_risk + '+base+' + I(length ** 2)'}
for name,formula in fits.items():
    result=smf.glm('event ~ '+formula,data=d,family=sm.families.Binomial()).fit(cov_type='cluster',cov_kwds={'groups':d.cluster,'use_correction':True})
    assert result.converged and np.linalg.matrix_rank(result.model.exog)==result.model.exog.shape[1]
    for term,c in result.params.items():
        z=dict(model=name,term=term,formula=formula,n=len(d),events=int(d.event.sum()),clusters=d.cluster.nunique(),coefficient=c,
          se=result.bse[term],OR=np.exp(c),lo=np.exp(result.conf_int().loc[term,0]),hi=np.exp(result.conf_int().loc[term,1]),p=result.pvalues[term])
        coef.append(z)
        if term.startswith('z_'):
            z['unit_SD']=d[term[2:]].std(ddof=0);orrows.append(z)
write(R,'26_D4_association.csv',orrows);write(R,'27_D4_terms.csv',coef)
print(pd.DataFrame(orrows)[['model','term','OR','lo','hi','p']].round(5).to_string(index=False))
buckets=[];pair=[]
for name,k in [('target',['target']),('target_LC',['target','LC']),('target_LC_len',['target','LC','length'])]:
    for g,x in d.groupby(k):
        pairs=int(x.event.sum()*(1-x.event).sum())
        pair.append(dict(by=name,stratum='|'.join(map(str,g)),n=len(x),events=int(x.event.sum()),pairs=pairs,informative=pairs>0))
write(R,'28_D4_common_support.csv',pair)
rng=np.random.default_rng(510061)
idx,group=pd.factorize(d.cluster);m=len(group)
W=rng.multinomial(m,np.full(m,1/m),BS)[:,idx]
for s in ['risk','composition_score','raw_risk']:
    cut=pd.qcut(d[s],4,labels=False)
    pp=[]
    for j,x in d.groupby(cut):
        w=W[:,(cut==j).to_numpy()]
        props=(w@x.event.to_numpy())/w.sum(1);pp.append(props)
        buckets.append(dict(score=s,quartile=j+1,n=len(x),events=int(x.event.sum()),fraction=x.event.mean(),lo=np.quantile(props,.025),hi=np.quantile(props,.975),score_min=x[s].min(),score_max=x[s].max()))
    dx=np.array(pp[-1])-pp[0]
    print(s,'Q4-Q1',np.round([buckets[-1]['fraction']-buckets[-4]['fraction'],*np.quantile(dx,[.025,.975])],4))
    buckets.append(dict(score=s,quartile='Q4-Q1',n=len(d),events=int(d.event.sum()),fraction=buckets[-1]['fraction']-buckets[-4]['fraction'],lo=np.quantile(dx,.025),hi=np.quantile(dx,.975)))
write(R,'29_D4_quartiles.csv',buckets)
# Pairwise differences with matched bootstrap indices, within antigen + LC as an added control.
with np.load(R/'20_bootstrap.npz') as boot:
    margin=[]
    for name in ['primary','target_LC','target_LC_len']:
        e=boot['D4_'+name+'_risk_within']-boot['D4_'+name+'_composition_score_within']
        margin.append(dict(context=name,delta_within=e[0],lo=np.nanquantile(e[1:],.025),hi=np.nanquantile(e[1:],.975),valid=np.isfinite(e[1:]).sum()))
write(R,'30_D4_matched_differences.csv',margin)
# The published calls are read directly, not retroactively fit to the new scores.
evidence=[]
for t,x in a.groupby('target'):
    for rule in ['risk_binary','published','paired_rule']:
        evidence.append(dict(target=t,rule=rule,n=len(x),positive=x[rule].sum(),agree_published_other=(x[rule]==x.published).sum(),
              octet=x.Octet.notna().sum(),elisa=x.ELISA.notna().sum(),discordant=x.discordant.sum()))
write(R,'31_D3_call_audit.csv',evidence)
# Ties in the length-only top-six reference are not resolved by observing outcomes.
sums=[]
for t,x in a.groupby('target'):
    for col in ['risk','length_score','composition_score','R3']:
        z=x[col]*(-1 if col=='R3' else 1)
        threshold=np.sort(z)[5];base=z<threshold;ties=z==threshold
        ant=x.experiment.str.startswith('anti-id')
        n=6-int(base.sum());m=int(ties.sum());success=int(ant[ties].sum());h=int(ant[base].sum())
        sums.append(dict(target=t,score=col,strictly_selected=base.sum(),ties=m,slots=n,anti_min=h+max(0,n+success-m),
            anti_max=h+min(success,n),anti_expected=h+n*success/m))
write(R,'32_D3_top6_bounds.csv',sums)
print('Spearman',stats.spearmanr(d.risk,d.composition_score).statistic,stats.spearmanr(d.risk,d.raw_risk).statistic)
