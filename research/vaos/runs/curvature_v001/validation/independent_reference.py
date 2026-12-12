"""Small independent numerical references, never used by benchmark training."""
from __future__ import annotations
import math
import numpy as np


def unpack_flat(theta, d, width=24):
    offset=d*width
    w=np.asarray(theta[:offset]).reshape(d,width)
    b=np.asarray(theta[offset:offset+width])
    v=np.asarray(theta[offset+width:offset+2*width])
    c=float(theta[-1])
    return w,b,v,c


def loop_predict(theta, x, width=24):
    """Scalar loops and math.fsum, independent of vectorized production code."""
    n,d=x.shape
    w,b,v,c=unpack_flat(theta,d,width)
    answer=[]
    for i in range(n):
        hidden=[]
        for j in range(width):
            z=math.fsum(float(x[i,k]*w[k,j]) for k in range(d))+float(b[j])
            hidden.append(max(0.,z)*float(v[j]))
        answer.append(math.fsum(hidden)+c)
    return np.array(answer)


def loop_jacobian(theta,x,width=24):
    n,d=x.shape
    w,b,v,c=unpack_flat(theta,d,width)
    jac=np.zeros((n,len(theta)))
    for i in range(n):
        for j in range(width):
            z=math.fsum(float(x[i,k]*w[k,j]) for k in range(d))+float(b[j])
            if z>0:
                for k in range(d):
                    jac[i,k*width+j]=v[j]*x[i,k]
                jac[i,d*width+j]=v[j]
            jac[i,d*width+width+j]=max(z,0.)
        jac[i,-1]=1.
    return jac


def residual_gradient_gram(theta,x,y,width=24):
    prediction=loop_predict(theta,x,width)
    jac=loop_jacobian(theta,x,width)
    residual=prediction-y
    gradient=np.zeros(len(theta))
    gram=np.zeros((len(theta),len(theta)))
    for r,row in zip(residual,jac):
        gradient+=r*row
        gram+=np.outer(row,row)
    gradient*=2/len(x)
    gram*=2/len(x)
    return float(np.mean(residual**2)),gradient,gram,jac


def armijo_reference(objective,theta,gradient,direction,step=1.,trials=12,c1=1e-4):
    """Direction is a positive descent vector: candidate=theta-step*direction."""
    current=objective(theta)
    slope=float(np.dot(gradient,direction))
    assert slope>0
    records=[]
    for trial in range(trials):
        scale=step*2.**(-trial)
        candidate=theta-scale*direction
        value=objective(candidate)
        bound=current-c1*scale*slope
        records.append({'trial':trial,'step':scale,'loss':value,'bound':bound})
        if np.isfinite(value) and value<=bound:
            return candidate,scale,records
    return theta.copy(),0.,records


class SequenceClock:
    """Deterministic test-only clock; no real timings are created with it."""
    def __init__(self,values,tail_increment=1.):
        self.values=list(values)
        self.tail_increment=float(tail_increment)
        self.calls=0
        self.last=None

    def __call__(self):
        index=self.calls
        self.calls+=1
        if index<len(self.values):
            self.last=float(self.values[index])
        else:
            self.last=float(self.last+self.tail_increment)
        return self.last
