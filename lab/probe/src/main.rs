use bump_sim::{brain::gauss,heist::TIME,rng::Rng,world::World};
use std::sync::atomic::{AtomicUsize,Ordering};
type W=Vec<f32>;
fn rd(p:&str)->W{std::fs::read(p).unwrap().chunks_exact(4).map(|c|f32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect()}
// fitness exactly as crews.rs play(): 10 own -5 opp +4 banked +2 close +.3 push +15 win
fn play(seed:u64,crews:&[&W])->Vec<(f64,f64,f64,f64)>{let nc=crews.len();let mut w=World::new_heist(seed,nc,3,false);w.render_enabled=false;
 for k in 0..nc{for s in 0..3{w.set_heist(k*3+s,crews[k].clone());}}
 while !w.round_over{w.step();}
 let h=w.heist.as_ref().unwrap();
 (0..nc).map(|k|{let own=h.vaults[k].score as f32;let opp=(0..nc).filter(|&j|j!=k).map(|j|h.vaults[j].score as f32).sum::<f32>()/(nc-1) as f32;let win=h.winner==k as i32;let st=h.stats[k];
 let f=10.0*own-5.0*opp+4.0*st.banked/TIME+2.0*h.closeness(k)+0.3*st.push+if win{15.0}else{0.0};(f as f64,own as f64,win as u8 as f64,(own-opp) as f64)}).collect()}
fn pm<R:Send>(n:usize,f:impl Fn(usize)->R+Sync)->Vec<R>{let nx=AtomicUsize::new(0);let t=std::thread::available_parallelism().unwrap().get().saturating_sub(2).max(1);
 let mut a:Vec<(usize,R)>=std::thread::scope(|s|{let h:Vec<_>=(0..t).map(|_|s.spawn(||{let mut l=vec![];loop{let i=nx.fetch_add(1,Ordering::Relaxed);if i>=n{break}l.push((i,f(i)));}l})).collect();h.into_iter().flat_map(|x|x.join().unwrap()).collect()});a.sort_by_key(|x|x.0);a.into_iter().map(|x|x.1).collect()}
fn main(){let r="../../runs/heist/theta";
 let th:Vec<W>=(0..4).map(|l|rd(&format!("{r}/L{l}/g037650.f32"))).collect();
 let mode=std::env::args().nth(1).unwrap();
 let lineup=|l:usize,m:usize|->(usize,[usize;3]){let o:Vec<usize>=(0..4).filter(|&j|j!=l).collect();let s=m%3;let a=o[(m/3)%3];let b=o[(m/3+1)%3];let mut c=[0;3];c[s]=l;c[(s+1)%3]=a;c[(s+2)%3]=b;(s,c)};
 if mode=="snr"{let (nd,nm)=(48usize,12usize);
  for l in [0usize,2]{let eps:Vec<W>=(0..nd).map(|p|{let mut g=Rng::new(9000+p as u64+100*l as u64,7);(0..th[l].len()).map(|_|gauss(&mut g)).collect()}).collect();
   for sg in [0.03f32,0.1]{let c:Vec<W>=(0..2*nd).map(|i|{let e=&eps[i/2];let s=if i%2==0{sg}else{-sg};th[l].iter().zip(e).map(|(t,x)|t+s*x).collect()}).collect();
   let o=pm(2*nd*nm,|i|{let (ci,m)=(i/nm,i%nm);let (s,cr)=lineup(l,m+ci/2*nm);let seed=777000+(ci/2*nm+m) as u64;let v:Vec<&W>=(0..3).map(|k|if k==s{&c[ci]}else{&th[cr[k]]}).collect();play(seed,&v)[s]});
   for (nmn,g) in [("fitness",0),("own",1),("win",2),("margin",3)]{let gx=|x:&(f64,f64,f64,f64)|[x.0,x.1,x.2,x.3][g];
    let mut d=vec![vec![0.0;nm];nd];let(mut a,mut b)=(vec![],vec![]);for p in 0..nd{for m in 0..nm{let u=gx(&o[2*p*nm+m]);let v=gx(&o[(2*p+1)*nm+m]);d[p][m]=u-v;a.push(u);b.push(v);}}
    let mean=|v:&[f64]|v.iter().sum::<f64>()/v.len() as f64;let var=|v:&[f64]|{let q=mean(v);v.iter().map(|x|(x-q).powi(2)).sum::<f64>()/(v.len()-1) as f64};
    let w=d.iter().map(|v|var(v)).sum::<f64>()/nd as f64;let bt=var(&d.iter().map(|v|mean(v)).collect::<Vec<_>>());let sig=bt-w/nm as f64;
    let (ma,mb)=(mean(&a),mean(&b));let co=a.iter().zip(&b).map(|(x,y)|(x-ma)*(y-mb)).sum::<f64>()/(a.len()-1) as f64;
    println!("L{l} sigma {sg} {nmn}: mean {:.2} sd/match {:.2} within-dir var {w:.1} signal var {sig:.2} (F={:.2}) reliability@2 {:.3} corr(+,-) {:.3}",(ma+mb)/2.0,var(&a).sqrt(),bt/(w/nm as f64),sig/(sig+w/2.0),co/(var(&a)*var(&b)).sqrt());}
  }}}
 else if mode=="conf"{let n=600;let av=|l:usize,k:usize|->W{let mut a=vec![0f32;th[l].len()];for j in 0..k{let g=37650-50*j;for(x,y)in a.iter_mut().zip(rd(&format!("{r}/L{l}/g{g:06}.f32"))){*x+=y/k as f32;}}a};
  let mut all=vec![vec![];3];
  for l in 0..4{let vs:Vec<W>=vec![th[l].clone(),av(l,100),av(l,200)];
   let o=pm(3*n,|i|{let(v,m)=(i/n,i%n);let(s,cr)=lineup(l,m);let c:Vec<&W>=(0..3).map(|k|if k==s{&vs[v]}else{&th[cr[k]]}).collect();play(91_000_000+(l*n+m) as u64,&c)[s]});
   let st=|x:&[f64]|{let q=x.len() as f64;let m=x.iter().sum::<f64>()/q;(m,(x.iter().map(|y|(y-m).powi(2)).sum::<f64>()/(q-1.0)/q).sqrt())};
   for v in 0..3{let df:Vec<f64>=(0..n).map(|i|o[v*n+i].0-o[i].0).collect();let dw:Vec<f64>=(0..n).map(|i|o[v*n+i].2-o[i].2).collect();let f:Vec<f64>=(0..n).map(|i|o[v*n+i].0).collect();let w:Vec<f64>=(0..n).map(|i|o[v*n+i].2).collect();
    println!("L{l} v{v} fit {:.1} d {:+.1}±{:.1} win {:.3} dwin {:+.3}±{:.3}",st(&f).0,st(&df).0,st(&df).1,st(&w).0,st(&dw).0,st(&dw).1);all[v].extend(df.iter().zip(&dw).map(|(a,b)|(*a,*b)));}}
  for v in 1..3{let a:Vec<f64>=all[v].iter().map(|x|x.0).collect();let b:Vec<f64>=all[v].iter().map(|x|x.1).collect();let st=|x:&[f64]|{let q=x.len() as f64;let m=x.iter().sum::<f64>()/q;(m,(x.iter().map(|y|(y-m).powi(2)).sum::<f64>()/(q-1.0)/q).sqrt())};println!("ALL v{v} dfit {:?} dwin {:?}",st(&a),st(&b));}}
 else if mode=="seat"{let n=300usize;let sg=0.03f32;let sign=[[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]];
  // per seed: 3 lineages, one fresh direction each; L4(2^3) four matches vs classic two seeds x (+,-) for one crew
  let o=pm(n,|i|{let c=[i%4,(i+1)%4,(i+2)%4];let mk=|l:usize,k:usize,s:f32|->W{let mut g=Rng::new((i*10+k) as u64+5_000_000,7);th[l].iter().map(|t|t+s*sg*gauss(&mut g)).collect()};
   let w:Vec<[W;2]>=(0..3).map(|k|[mk(c[k],k,1.0),mk(c[k],k,-1.0)]).collect();let sd=70_000_000+2*i as u64;
   let y:Vec<Vec<(f64,f64,f64,f64)>>=sign.iter().map(|s|play(sd,&[&w[0][(s[0]<0) as usize],&w[1][(s[1]<0) as usize],&w[2][(s[2]<0) as usize]])).collect();
   let l4:Vec<f64>=(0..3).map(|k|(0..4).map(|j|sign[j][k] as f64*y[j][k].0).sum::<f64>()/2.0).collect();
   let cl:f64=(0..2).map(|q|{let a=play(sd+q,&[&w[0][0],&th[c[1]],&th[c[2]]])[0].0;let b=play(sd+q,&[&w[0][1],&th[c[1]],&th[c[2]]])[0].0;(a-b)/2.0}).sum();(l4,cl)});
  let v=|x:&[f64]|{let q=x.len() as f64;let m=x.iter().sum::<f64>()/q;x.iter().map(|y|(y-m).powi(2)).sum::<f64>()/(q-1.0)};
  let a:Vec<f64>=o.iter().flat_map(|x|x.0.clone()).collect();let b:Vec<f64>=o.iter().map(|x|x.1).collect();let c0:Vec<f64>=o.iter().map(|x|x.0[0]).collect();
  println!("contrast variance, 4 matches each: L4 3-crew {:.0} (crew0 {:.0}, yields 3 contrasts) ; classic {:.0} (yields 1). info per match gain = {:.2}x",v(&a),v(&c0),v(&b),3.0*v(&b)/v(&a));}
 else{let n=300;let av=|l:usize,k:usize|->W{let mut a=vec![0f32;th[l].len()];for j in 0..k{let g=37650-50*j;for(x,y)in a.iter_mut().zip(rd(&format!("{r}/L{l}/g{g:06}.f32"))){*x+=y/k as f32;}}a};
  for l in 0..4{let vs:Vec<(String,W)>=vec![("latest".into(),th[l].clone()),("avg10(500g)".into(),av(l,10)),("avg40(2000g)".into(),av(l,40)),("avg100(5000g)".into(),av(l,100)),("old -2000g".into(),rd(&format!("{r}/L{l}/g035650.f32")))];
   let o=pm(vs.len()*n,|i|{let(v,m)=(i/n,i%n);let(s,cr)=lineup(l,m);let c:Vec<&W>=(0..3).map(|k|if k==s{&vs[v].1}else{&th[cr[k]]}).collect();play(555000+m as u64,&c)[s]});
   for v in 0..vs.len(){let s=&o[v*n..(v+1)*n];let q=|f:&dyn Fn(usize)->f64|{let x:Vec<f64>=(0..n).map(|i|f(i)).collect();let m=x.iter().sum::<f64>()/n as f64;let sd=(x.iter().map(|y|(y-m).powi(2)).sum::<f64>()/(n-1) as f64).sqrt();(m,sd/(n as f64).sqrt())};
    let f=q(&|i|s[i].0);let dd=q(&|i|s[i].0-o[i].0);let w=q(&|i|s[i].2);let ow=q(&|i|s[i].1);println!("L{l} {:<14} fit {:.1} (d {:+.1}±{:.1}) own {:.2} win {:.3}±{:.3}",vs[v].0,f.0,dd.0,dd.1,ow.0,w.0,w.1);}}}
}
