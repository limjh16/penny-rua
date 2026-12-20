"""Cut the pauses where the agent was thinking: keep 8 s after each call starts (12 s for turns)."""
import json, sys, numpy as np
z=np.load(sys.argv[1]); j=json.load(open(sys.argv[2])); T=z['t']; keep=np.zeros(len(T),bool)
for e in j: keep|=(T>=e['sim_t'])&(T<e['sim_t']+(12 if e['tool']=='turn' else 7))
t=T[keep]; new=np.arange(len(t))*np.median(np.diff(T))
for e in j: e['sim_t']=float(new[np.searchsorted(t,e['sim_t'])])
np.savez_compressed(sys.argv[3],qpos=z['qpos'][keep],t=new); json.dump(j,open(sys.argv[3].replace('.npz','.json'),'w'),indent=1)
