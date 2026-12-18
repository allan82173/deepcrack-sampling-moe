"""Pairwise difficulty ranker for five annotated training-tile descriptors."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial.distance import cdist

def transform(ref,x):
    cols=[]
    for a,b in zip(ref.T,x.T):
        v=np.sort(a)
        cols.append((np.searchsorted(v,b,'left')+np.searchsorted(v,b,'right'))/(2*len(v)))
    return np.column_stack(cols)

def basis(x):
    u=2*x-1
    return np.column_stack([u]+[u[:,i]*u[:,j] for i in range(u.shape[1]) for j in range(i,u.shape[1])])

class Ranker:
    def fit(self,x,loss,parent):
        self.ref=x.copy()
        z=basis(transform(x,x))
        order=np.argsort(-loss,kind='stable')
        self.hard=order[:len(x)//4]
        low=order[len(x)//4:]
        i,j=np.meshgrid(self.hard,low,indexing='ij')
        keep=parent[i]!=parent[j]
        i,j=i[keep],j[keep]
        delta=z[i]-z[j]
        freq=lambda ids:np.bincount(parent[ids],minlength=parent.max()+1)
        w=1./(freq(self.hard)[parent[i]]*freq(low)[parent[j]])
        w/=w.sum()
        def objective(beta):
            s=delta@beta
            return w@np.logaddexp(0,-s)+.05*(beta@beta), -(w*expit(-s))@delta+.1*beta
        res=minimize(objective,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B')
        if not res.success: raise ValueError(res.message)
        self.beta=res.x
        return self

    def save(self,path):
        np.savez_compressed(path,ref=self.ref,beta=self.beta,hard=self.hard)

    @classmethod
    def load(cls,path):
        model=cls()
        with np.load(path) as checkpoint:
            model.ref=checkpoint['ref']
            model.beta=checkpoint['beta']
            model.hard=checkpoint['hard']
        return model

    def predict(self,x):
        return basis(transform(self.ref,x))@self.beta

    def matched(self,x,order):
        # Greedy 1:1 transport from the high-loss anchors, as in the earlier study.
        dist=cdist(transform(self.ref,self.ref[self.hard]),transform(self.ref,x))
        picked=[]
        for row in order:
            j=int(dist[row].argmin())
            picked.append(j)
            dist[:,j]=np.inf
        return np.asarray(picked)
