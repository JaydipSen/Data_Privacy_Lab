import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Privacy Models Laboratory",page_icon="🔐",layout="wide")
CATEGORIES=["Asthma","Diabetes","Flu","Healthy","Hypertension"]

def generate(n,seed):
    r=np.random.default_rng(seed)
    age=np.clip(np.rint(r.normal(43,17,n)),18,89).astype(int)
    z3=r.choice(["100","101","102","103","104","105","106","107"],n)
    zipc=np.array([a+str(b)+"XX" for a,b in zip(z3,r.integers(0,10,n))])
    gender=r.choice(["Female","Male","Non-binary"],n,p=[.49,.48,.03])
    occ=r.choice(["Education","Healthcare","Technology","Retail","Manufacturing","Other"],n)
    probs=np.tile([.16,.18,.20,.24,.22],(n,1))
    risk=(age>=60)*.15+np.isin(occ,["Healthcare","Manufacturing"])*.04
    probs[:,1]*=(1+risk); probs[:,4]*=(1+risk); probs/=probs.sum(axis=1,keepdims=True)
    cond=[r.choice(CATEGORIES,p=p) for p in probs]
    return pd.DataFrame({"Age":age,"ZIP":zipc,"Gender":gender,"Occupation":occ,"Condition":cond})

def generalize(df, qis, age, zipg, gender, occupation):
    d=df.copy()
    if "Age" in qis:
        if age=="Exact": d["Age"]=d.Age.astype(str)
        elif age=="5-year bands": d["Age"]=(d.Age//5*5).astype(str)+"-"+(d.Age//5*5+4).astype(str)
        elif age=="10-year bands": d["Age"]=(d.Age//10*10).astype(str)+"-"+(d.Age//10*10+9).astype(str)
        elif age=="20-year bands": d["Age"]=(d.Age//20*20).astype(str)+"-"+(d.Age//20*20+19).astype(str)
        else: d["Age"]=np.where(d.Age<40,"Adult",np.where(d.Age<65,"Middle-aged","Senior"))
    if "ZIP" in qis:
        d["ZIP"]=d.ZIP.astype(str).str[:({"Full ZIP":6,"First 4 characters":4,"First 3 characters":3,"Suppress all":0}[zipg])]
        if zipg=="Suppress all": d["ZIP"]="*"
        elif zipg=="First 4 characters": d["ZIP"]+="**"
        elif zipg=="First 3 characters": d["ZIP"]+="***"
    if "Gender" in qis:
        if gender=="Suppress all": d["Gender"]="*"
        elif gender=="Grouped": d["Gender"]=d.Gender.map({"Female":"Group A","Male":"Group B","Non-binary":"Group C"})
    if "Occupation" in qis:
        if occupation=="Suppress all": d["Occupation"]="*"
        elif occupation=="Broad sector":
            d["Occupation"]=d.Occupation.map({"Education":"Services","Healthcare":"Services","Technology":"Services","Retail":"Commerce","Manufacturing":"Industry","Other":"Other"})
    return d

def metrics(df,qis,sensitive):
    cols=qis or []
    if cols: groups=df.groupby(cols,dropna=False)[sensitive]
    else: groups=df.groupby(lambda _:0)[sensitive]
    rows=[]
    global_vals=sorted(df[sensitive].unique())
    global_p=df[sensitive].value_counts(normalize=True).reindex(global_vals,fill_value=0).to_numpy()
    for key, vals in groups:
        key=key if isinstance(key,tuple) else (key,)
        row={c:v for c,v in zip(cols,key)}
        counts=vals.value_counts().reindex(global_vals,fill_value=0)
        p=(counts/counts.sum()).to_numpy()
        # Ordered categorical, normalized 1-D EMD.
        td=float(np.abs(np.cumsum(p-global_p)[:-1]).sum()/max(1,len(p)-1))
        probs=counts[counts>0]/len(vals)
        entropy=float(-(probs*np.log2(probs)).sum())
        row.update({"Records":len(vals),"Distinct sensitive values":int((counts>0).sum()),
                    "Entropy (bits)":entropy,"Effective diversity":2**entropy,
                    "t-distance":td,"Sensitive distribution":counts.to_dict()})
        rows.append(row)
    return pd.DataFrame(rows),global_vals,global_p

st.title("🔐 Privacy Models Laboratory")
st.markdown("Interactive exploration of **k-anonymity, l-diversity and t-closeness** using a fully synthetic health-style dataset.")
st.info("Educational simulation only. No real personal or patient records are used. Threshold satisfaction is not a guarantee of anonymity or legal compliance.")

with st.sidebar:
    st.header("Dataset")
    n=st.slider("Number of records",200,5000,1200,100)
    seed=st.number_input("Random seed",0,99999,42)
    st.header("Privacy configuration")
    qis=st.multiselect("Quasi-identifiers",["Age","ZIP","Gender","Occupation"],["Age","ZIP","Gender"])
    sensitive=st.selectbox("Sensitive attribute",["Condition"])
    k=st.slider("k threshold",2,20,5)
    l=st.slider("l threshold",2,5,2)
    t=st.slider("t threshold",.01,.50,.20,.01)
    st.header("Generalization")
    age=st.selectbox("Age",["Exact","5-year bands","10-year bands","20-year bands","Broad age groups"],index=2)
    zipg=st.selectbox("ZIP",["Full ZIP","First 4 characters","First 3 characters","Suppress all"],index=2)
    gender=st.selectbox("Gender",["Exact","Grouped","Suppress all"])
    occupation=st.selectbox("Occupation",["Exact","Broad sector","Suppress all"],index=1)
    suppress=st.checkbox("Suppress records in classes smaller than k",False)
    regenerate=st.button("Generate / apply settings",type="primary",use_container_width=True)

if "source" not in st.session_state or regenerate:
    st.session_state.source=generate(n,int(seed))
raw=st.session_state.source
trans=generalize(raw,qis,age,zipg,gender,occupation)
eq,sv,global_p=metrics(trans,qis,sensitive)
suppressed=0
if suppress and len(eq):
    small=eq[eq.Records<k]
    if len(small):
        qi=qis
        if qi:
            key_df=trans[qi].astype(str).agg("¦".join,axis=1)
            small_keys=set(small[qi].astype(str).agg("¦".join,axis=1))
            mask=key_df.isin(small_keys)
            trans.loc[mask,qi]="*"
            suppressed=int(mask.sum())
        eq,sv,global_p=metrics(trans,qis,sensitive)
eq=eq.sort_values("Records").reset_index(drop=True)
min_k=int(eq.Records.min()) if len(eq) else len(trans)
min_l=int(eq["Distinct sensitive values"].min()) if len(eq) else len(sv)
max_t=float(eq["t-distance"].max()) if len(eq) else 0
kpass=min_k>=k; lpass=min_l>=l; tpass=max_t<=t
a,b,c,d,e=st.columns(5)
a.metric("Records",f"{len(raw):,}")
b.metric("Equivalence classes",f"{len(eq):,}")
c.metric("Observed k",min_k,f"Target ≥ {k}",delta_color="normal" if kpass else "inverse")
d.metric("Observed l",min_l,f"Target ≥ {l}",delta_color="normal" if lpass else "inverse")
e.metric("Maximum t-distance",f"{max_t:.3f}",f"Target ≤ {t:.2f}",delta_color="normal" if tpass else "inverse")
if kpass and lpass and tpass: st.success("All three configured thresholds are satisfied.")
else: st.warning("Thresholds not all satisfied: "+", ".join(x for x,v in [("k-anonymity",kpass),("l-diversity",lpass),("t-closeness",tpass)] if not v))

tabs=st.tabs(["Overview","k-Anonymity","l-Diversity","t-Closeness","Generalization & suppression","Record explorer","Data & export"])
with tabs[0]:
    st.subheader("Overall privacy assessment")
    st.dataframe(pd.DataFrame({"Criterion":["k-anonymity","l-diversity","t-closeness"],
      "Observed":[min_k,min_l,round(max_t,4)],"Requirement":[f"≥ {k}",f"≥ {l}",f"≤ {t:.2f}"],
      "Pass":[kpass,lpass,tpass]}),use_container_width=True,hide_index=True)
    x,y=st.columns(2)
    x.plotly_chart(px.histogram(eq,x="Records",nbins=30,title="Equivalence-class size distribution"),use_container_width=True)
    y.plotly_chart(px.histogram(eq,x="Distinct sensitive values",title="Sensitive-value diversity per class"),use_container_width=True)
    st.plotly_chart(px.scatter(eq,x="Records",y="t-distance",size="Records",color="Distinct sensitive values",
                               hover_data=["Effective diversity"],title="Class size, diversity and t-distance"),use_container_width=True)
with tabs[1]:
    st.subheader("k-Anonymity")
    st.markdown("Every equivalence class must contain at least **k** records.")
    st.latex(r"k_{observed}=\\min_{E\\in\\mathcal{E}}|E|")
    fig=px.bar(eq,x=eq.index.astype(str),y="Records",color=eq.Records>=k,
               labels={"x":"Equivalence class","Records":"Records","color":"Meets k"},
               title="Equivalence-class sizes")
    fig.add_hline(y=k,line_dash="dash",annotation_text=f"k = {k}")
    st.plotly_chart(fig,use_container_width=True)
    st.plotly_chart(px.box(eq,y="Records",points="all",title="Class-size spread"),use_container_width=True)
    st.write(f"Classes smaller than k: **{int((eq.Records<k).sum())} / {len(eq)}**")
    st.dataframe(eq[qis+["Records"]],use_container_width=True,hide_index=True)
with tabs[2]:
    st.subheader("l-Diversity")
    st.markdown("Distinct l-diversity requires at least **l distinct sensitive values** in every equivalence class.")
    st.latex(r"|\\{s(r):r\\in E\\}|\\geq l")
    x,y=st.columns(2)
    x.plotly_chart(px.histogram(eq,x="Distinct sensitive values",color=eq["Distinct sensitive values"]>=l,title="Distinct values per class"),use_container_width=True)
    y.plotly_chart(px.histogram(eq,x="Effective diversity",nbins=25,title="Entropy-based effective diversity (2ᴴ)"),use_container_width=True)
    st.plotly_chart(px.scatter(eq,x="Distinct sensitive values",y="Entropy (bits)",size="Records",color="Records",
                               title="Distinct diversity versus entropy"),use_container_width=True)
    st.dataframe(eq[qis+["Records","Distinct sensitive values","Entropy (bits)","Effective diversity"]],use_container_width=True,hide_index=True)
    st.caption("Pass/fail uses distinct l-diversity. Entropy diversity is a diagnostic; recursive (c,l)-diversity is not implemented.")
with tabs[3]:
    st.subheader("t-Closeness")
    st.markdown("Each equivalence class's sensitive-value distribution is compared with the global distribution. The maximum class distance must be no greater than **t**.")
    st.latex(r"D(P_E,P_{global})\\leq t")
    fig=px.bar(eq,x=eq.index.astype(str),y="t-distance",color=eq["t-distance"]<=t,
               labels={"x":"Equivalence class","t-distance":"Normalized EMD","color":"Meets t"},
               title="t-distance by equivalence class")
    fig.add_hline(y=t,line_dash="dash",annotation_text=f"t = {t}")
    st.plotly_chart(fig,use_container_width=True)
    st.plotly_chart(px.histogram(eq,x="t-distance",nbins=30,title="Distribution of t-distances"),use_container_width=True)
    idx=st.selectbox("Choose a class to inspect",eq.index.tolist(),format_func=lambda i:f"Class {i+1} ({eq.loc[i,'Records']} records)")
    local=pd.Series(eq.loc[idx,"Sensitive distribution"]).reindex(sv,fill_value=0)
    local=local/local.sum()
    comp=pd.DataFrame({"Sensitive value":sv,"Global":global_p,"Selected class":local.values})
    st.plotly_chart(px.bar(comp.melt(id_vars="Sensitive value",var_name="Distribution",value_name="Proportion"),
                           x="Sensitive value",y="Proportion",color="Distribution",barmode="group",
                           title="Global versus class sensitive distribution"),use_container_width=True)
    st.caption("Distance uses normalized one-dimensional EMD over a fixed sorted category order. Results depend on this ordering and are an educational convention.")
with tabs[4]:
    st.subheader("Generalization and suppression")
    st.dataframe(pd.DataFrame({"Attribute":["Age","ZIP","Gender","Occupation"],
      "Transformation":[age,zipg,gender,occupation]}),use_container_width=True,hide_index=True)
    x,y=st.columns(2)
    x.metric("Suppressed records",suppressed)
    y.metric("Suppression rate",f"{suppressed/len(raw):.1%}")
    st.plotly_chart(px.bar(eq,x=eq.index.astype(str),y="Records",title="Class sizes after transformation"),use_container_width=True)
    st.warning("Suppression is a simple demonstration: QI values in initially undersized classes are masked, then classes are recomputed. It is not an optimized anonymization algorithm.")
with tabs[5]:
    count=st.slider("Rows to inspect",5,100,20)
    x,y=st.columns(2)
    x.markdown("**Synthetic source records**"); x.dataframe(raw.head(count),use_container_width=True,hide_index=True)
    y.markdown("**Generalized / suppressed records**"); y.dataframe(trans.head(count),use_container_width=True,hide_index=True)
with tabs[6]:
    st.dataframe(raw.head(100),use_container_width=True)
    st.download_button("Download source dataset CSV",raw.to_csv(index=False).encode(),"synthetic_source_dataset.csv")
    st.download_button("Download generalized dataset CSV",trans.to_csv(index=False).encode(),"generalized_dataset.csv")
    st.download_button("Download equivalence-class metrics CSV",eq.drop(columns=["Sensitive distribution"]).to_csv(index=False).encode(),"equivalence_class_metrics.csv")
    summary=pd.DataFrame([{"k":k,"l":l,"t":t,"observed_k":min_k,"observed_l":min_l,"observed_max_t":max_t,
                           "k_pass":kpass,"l_pass":lpass,"t_pass":tpass,"suppressed_records":suppressed,
                           "quasi_identifiers":", ".join(qis)}])
    st.download_button("Download assessment summary CSV",summary.to_csv(index=False).encode(),"privacy_assessment_summary.csv")
    st.json({"records":len(raw),"quasi_identifiers":qis,"sensitive_attribute":sensitive,
             "thresholds":{"k":k,"l":l,"t":t}})
st.divider()
st.markdown("**Suggested exercise:** start with exact quasi-identifiers, then generalize Age and ZIP. Compare how k, l and t change. Passing one criterion does not imply passing the others.")
