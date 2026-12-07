"""Numerical check that the fast trainer follows the DeepXDE reference.

Twenty Adam steps are taken with the DeepXDE path of battwin_ext.py and
with the forward-mode loop of battwin_fast.py from the same seed. The
script prints the eight loss components at the first step for both paths
and the largest difference between the two parameter vectors after the
twenty steps.
"""
import os, time
os.environ.setdefault("DDE_BACKEND", "pytorch")
import numpy as np, torch
import battwin_ext as B, battwin_fast as F
import paths as P

CSV = P.data("camp.csv")

# ---------- DeepXDE reference: 20 Adam steps ----------
import deepxde as dde
import pandas as pd
dde.config.set_default_float("float64")
dde.config.set_random_seed(42)
rng = np.random.default_rng(42)
df = pd.read_csv(CSV)
x_all = df[["time","C_rate","Reynolds","thickness"]].to_numpy(float)
idx = rng.permutation(len(df)); n_test = int(0.2*len(df))
x_train = x_all[idx[n_test:]]
t_train = df["Tavg"].to_numpy(float)[idx[n_test:]][:,None]
v_train = df["V_term"].to_numpy(float)[idx[n_test:]][:,None]
geom = dde.geometry.Hypercube(B.LOWER.tolist(), B.UPPER.tolist())
pool = geom.random_points(60000); pool = pool[pool[:,0]<=3600.0/pool[:,1]][:20000]
anchors = np.vstack([pool, x_train])
CFG = B.CFG

def geometry_terms(x):
    d = x[:,3:4]*1e-3; r_in=CFG.d_cell/2.0; r_out=r_in+d
    v_out=np.pi*r_out**2*(CFG.l_cell+2.0*d); v_in=np.pi*r_in**2*CFG.l_cell
    return (CFG.m_cell*CFG.cp_cell+CFG.rho_pcm*(v_out-v_in)*CFG.cp_pcm_eff,
            2.0*np.pi*r_out*CFG.l_cell+2.0*np.pi*r_out**2)

def pde(x,y):
    c_rate=x[:,1:2]; temp,v1=y[:,0:1],y[:,1:2]
    r0,r1,c1,h=y[:,2:3],y[:,3:4],y[:,4:5],y[:,5:6]
    current=c_rate*CFG.cap_ah; c_th,area=geometry_terms(x)
    dt_dt=dde.grad.jacobian(y,x,i=0,j=0); dv1_dt=dde.grad.jacobian(y,x,i=1,j=0)
    res_t=(c_th*dt_dt-current**2*r0-v1**2/r1+h*area*(temp-CFG.t_inf))/CFG.q_ref
    res_v=(dv1_dt+v1/(r1*c1)-current/c1)*CFG.tau_ref/CFG.v_ref
    out=[res_t,res_v]
    for comp,scale in ((2,CFG.r0_max),(3,CFG.r1_max),(4,CFG.c1_max),(5,CFG.h_max)):
        out.append(dde.grad.jacobian(y,x,i=comp,j=0)*CFG.t_max/scale)
    return out

def ft(x):
    lo=torch.as_tensor(B.LOWER,dtype=x.dtype); hi=torch.as_tensor(B.UPPER,dtype=x.dtype)
    return 2.0*(x-lo)/(hi-lo)-1.0

def ot(x,y):
    ramp=1.0-torch.exp(-x[:,0:1]/10.0)
    sc=lambda raw,lo,hi: lo+(hi-lo)*torch.sigmoid(raw)
    return torch.cat([CFG.t_inf+CFG.dt_max*torch.sigmoid(y[:,0:1])*ramp,
        CFG.v1_max*torch.tanh(y[:,1:2])*ramp,
        sc(y[:,2:3],CFG.r0_min,CFG.r0_max),sc(y[:,3:4],CFG.r1_min,CFG.r1_max),
        sc(y[:,4:5],CFG.c1_min,CFG.c1_max),sc(y[:,5:6],CFG.h_min,CFG.h_max)],dim=1)

def vterm(x,y,_):
    soc=1.0-x[:,1:2]*x[:,0:1]/3600.0; cur=x[:,1:2]*CFG.cap_ah
    return CFG.ocv_0+(CFG.ocv_1-CFG.ocv_0)*soc-cur*y[:,2:3]-y[:,1:2]

bcs=[dde.icbc.PointSetBC(x_train,t_train,component=0),
     dde.icbc.PointSetOperatorBC(x_train,v_train,vterm)]
data=dde.data.PDE(geom,pde,bcs,num_domain=0,num_boundary=0,anchors=anchors)
net=dde.nn.FNN([4]+[64]*4+[6],"tanh","Glorot normal")
net.apply_feature_transform(ft); net.apply_output_transform(ot)
model=dde.Model(data,net)
model.compile("adam",lr=1e-3,loss_weights=[1,1,10,10,10,10,20,200])
t0 = time.time()
lh = model.train(iterations=20, display_every=20)
dt_ref = (time.time() - t0) / 20
# DeepXDE reports each component already multiplied by its loss weight
ref_loss0 = np.array(lh[0].loss_train[0])   # weighted components at step 0
ref_params = torch.cat([p.detach().flatten() for p in net.parameters()]).clone()
print("dde  weighted components step0:", ref_loss0)

# ---------- fast loop: same 20 steps ----------
core, net_fn, dat = F.build_fast(CSV, seed=42)
loss_fn = F.make_loss_fn(core, net_fn, dat)
tot0, comps0 = loss_fn()
c0 = np.array([float(c) for c in comps0])
c0 = c0 * np.array([1.0, 1.0, 10.0, 10.0, 10.0, 10.0, 20.0, 200.0])
print("fast weighted components step0:", c0)
print("rel diff step0:", np.max(np.abs(c0-ref_loss0)/np.maximum(np.abs(ref_loss0),1e-30)))

opt = torch.optim.Adam(core.parameters(), lr=1e-3)
t0=time.time()
for it in range(20):
    opt.zero_grad(); tot,_ = loss_fn(); tot.backward(); opt.step()
dt=(time.time()-t0)/20
fast_params = torch.cat([p.detach().flatten() for p in core.parameters()])
pdiff = float((fast_params-ref_params).abs().max())
pref = float(ref_params.abs().max())
print(f"per iteration: fast {dt*1000:.0f} ms, DeepXDE {dt_ref*1000:.0f} ms "
      "(the DeepXDE figure includes its start-up)")
print(f"param max|diff| after 20 steps: {pdiff:.3e}  (max|param| {pref:.3f})")
