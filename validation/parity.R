library(protectBayes)
d<-read.csv('validation/parity-data.csv',check.names=FALSE)
x<-as.matrix(d[setdiff(names(d),'y')]); y<-d$y
rows<-list()
for(method in c('lasso','elastic_net','ridge','high_dim')) {
  X<-if(method=='high_dim') x[1:4,,drop=FALSE] else x
  Y<-if(method=='high_dim') y[1:4] else y
  common<-list(x=X,y=Y,protected=c('x1','x3'),draws=4000,warmup=1000,chains=4,seed=124)
  f<-if(method %in% c('lasso','high_dim')) do.call(protect_lasso,common) else
    do.call(protect_elastic_net,c(common,list(lasso=if(method=='ridge')0 else 1.2,ridge=.7)))
  a<-as_draws(f)
  tab<-as.data.frame(posterior::summarise_draws(a,'mean','sd','mcse_mean','mcse_sd','rhat','ess_bulk'))
  tab$method<-method;rows[[method]]<-tab
}
write.csv(do.call(rbind,rows),'validation/parity-r.csv',row.names=FALSE)
