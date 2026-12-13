from run import *
B,rc,fc=learn();np.savez(P/'dictionary.npz',**B,mu=MU,T=T,K=K,KO=KO,S=S,amp=amp,stable_vectors=Qs,rawcs=rc,functional_cs=fc)
print('dictionary SHA256',hashlib.sha256((P/'dictionary.npz').read_bytes()).hexdigest())
