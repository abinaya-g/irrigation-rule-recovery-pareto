import os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pareto_rule_analysis as r, irrigation_analysis as ia
df,_,_=ia.load(); pool=df[df.Irrigation_Type!="Rainfed"]
c=[]
for i,row in pool[(pool.Crop_Type=="Maize")&(pool.Crop_Growth_Stage=="Flowering")&(pool.Soil_Moisture<15)].iterrows():
    s=ia.scen_params(row)
    if r.d_sat(s)>r.LO and ia.d_star(s)<=r.HI: c.append((r.d_sat(s),i,row,s))
c.sort(key=lambda t:-t[0]); d1,i,row,s=c[0]
print("record",i,row.Soil_Type,row.Irrigation_Type,row.Water_Source,row.Soil_Moisture,"ds",d1,"dstar",ia.d_star(s),"drain",s["dr0"]/s["ea"],len(c))
LO,HI=r.LO,r.HI; d=np.linspace(LO,HI,2000); V,R,En,_,_=ia.objectives(d,s); d2=ia.d_star(s)
Fn,_,_=ia.run_moea(s,"NSGA-II",ia.SEED,LO,HI); Fm,_,_=ia.run_moea(s,"MOPSO-CD",ia.SEED,LO,HI)
fig,ax=plt.subplots(1,3,figsize=(13,3.9))
ax[0].plot(d,R,c="#2E5E8C"); ax[0].axvline(d1,ls="-.",c="0.4",lw=.9,label=f"saturation depth d_s = {d1:.2f} mm")
ax[0].axvline(d2,ls="--",c="#C0392B",lw=.9,label=f"stress removed d* = {d2:.2f} mm")
ax[0].set_ylim(-.05,1.45); ax[0].set_xlabel("Gross depth d (mm)"); ax[0].set_ylabel("Risk index R"); ax[0].legend(frameon=False,fontsize=8,loc="upper right")
seg=(d>d1)&(d<=d2)
ax[1].plot(V,R,c="0.8",lw=4,label="all depths in [5, 80] mm"); ax[1].plot(V[seg],R[seg],c="#2E5E8C",lw=1.5,label="exact Pareto segment")
ax[1].scatter([V[0]],[R[0]],s=60,c="#2E5E8C",zorder=4,label="isolated Pareto point (5 mm)")
ax[1].scatter(Fn[:,0],Fn[:,1],s=14,c="#E0A030",zorder=5,label="NSGA-II"); ax[1].scatter(Fm[:,0],Fm[:,1],s=8,marker="x",c="#4C9F70",zorder=5,label="MOPSO-CD")
ax[1].set_ylim(-.05,1.45); ax[1].set_xlabel("Gross water V (m³)"); ax[1].set_ylabel("Risk index R"); ax[1].legend(frameon=False,fontsize=7,loc="upper right")
ax[2].plot(V,En,c="#7D3C98"); ax[2].set_xlabel("Gross water V (m³)"); ax[2].set_ylabel("Pumping energy E (kWh)")
fig.suptitle(f"Maize, Flowering, {row.Soil_Type} soil, {row.Irrigation_Type}, {row.Water_Source}; Soil_Moisture = {row.Soil_Moisture:.2f}%",y=1.02)
plt.tight_layout(); plt.savefig(os.path.join(ia.FD,"fig_exact_front_case.png"),dpi=300,bbox_inches="tight")
