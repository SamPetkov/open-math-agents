#!/usr/bin/env python3
"""Rigorous certified enclosure of the limiting steepness s_ext = H / lambda
of the extreme 120-degree-crest deep-water Stokes wave.

Sole author: Samuil Petkov.
Pure Python 3.12 standard library (exact integer arithmetic and outward-rounded
intervals; zero floating-point assumptions; zero external dependencies).

Architecture:
  1. Hybrid Grant-power + deterministic dyadic tapered-pole primal trial H(z)
     with zero-freeness on D-bar certified by the Harmonic Minimum Principle.
  2. Exact analytic complex-exponent + analytically trough-factorized HEIGHT
     adjoint F_H(z) = G_{m0}(z)*log(1+z) + R_smooth(z) solving the adjoint ODE
     without Clausen convolutions, yielding quadratic O(eps_primal^2) error.
  3. Simultaneous panel certification via Bernstein-ellipse |zeta|=4 complex
     interval arithmetic (Harmonic Min Principle + Max Modulus Principle),
     Chebyshev-Gauss curvature bounds, and exact Fejer-1 signed quadrature.
  4. Exact truncated 3-channel Puiseux interval algebra on the crest cap [0, s0].
  5. Exact 2-channel Taylor-log interval algebra on the trough cap [pi-sig0, pi].
  6. Weighted s^(7/8) kernel contraction ||D Psi(f_bar)||_X < 0.92 and
     Kobayashi (2010) global uniqueness verification.
"""
import base64
import json
import sys
from fractions import Fraction
from math import isqrt
# --- DATA HEADER INJECTED HERE BY BUILDER ---
PBOX = 640; CBOX = 192; BP = 576; BA = 384
L_DEG_P = 132; L_DEG_A = 92
J_CREST = 58; J_TROUGH = 36
A_CUT_NUM = 8; A_CUT_DEN = 1; D_TROUGH = 18
N_CHEB_TOP = 276; N_CHEB_OCT = 256; OUT_DECIMALS = 155
Q_EXP = 512; Q_CP = 304; Q_CA = 288; Q_TA = 448
MU1_INT = 0xcd7c603302f1f509f235cf96c657f745d07256cde8e288997bfa4407c76253fc4be002ebb72e8a81f47faa5dd6a88ac3c3ad8501625116b4975e6b0d4224998e
MU2_INT = 0x2e81657460bb53b12313c8d09c0cb4f41a376df4824eed8364e0c96920bed37d7aa19ec2400199b82c06fab384c9734b5d5c36eb999db206491d79eb93cc29b56
MU3_INT = 0x4f034573d22f2da28dd3b66b8da2298205b6302121f7eb7237e63341e9c319a18f88947cb0403e3df4fc65e54f88a9d3f48c359c5b586f743e11740f727a9a969
OMG_INT = 0xb6dc843f645f5c92702a01bdb8fa391630435b141723a984ad4a6f48168f98ccc22b7b66f0b43572a1e892edc86865114f9728633d7b2304c194e43b647f2b37
EXPS_P = ((0, 1, 0, 0), (0, 2, 0, 0), (1, 1, 0, 0), (0, 3, 0, 0), (1, 2, 0, 0), (2, 1, 0, 0), (0, 0, 1, 0), (0, 4, 0, 0), (1, 3, 0, 0), (2, 2, 0, 0), (0, 1, 1, 0), (3, 1, 0, 0), (1, 0, 1, 0), (0, 5, 0, 0), (1, 4, 0, 0), (2, 3, 0, 0), (0, 2, 1, 0), (3, 2, 0, 0), (1, 1, 1, 0), (4, 1, 0, 0), (0, 6, 0, 0), (2, 0, 1, 0), (0, 0, 0, 1), (1, 5, 0, 0), (2, 4, 0, 0), (0, 3, 1, 0), (3, 3, 0, 0), (1, 2, 1, 0), (4, 2, 0, 0), (0, 7, 0, 0), (2, 1, 1, 0), (0, 1, 0, 1), (5, 1, 0, 0), (0, 0, 2, 0), (1, 6, 0, 0), (3, 0, 1, 0), (1, 0, 0, 1), (2, 5, 0, 0), (0, 4, 1, 0), (3, 4, 0, 0), (1, 3, 1, 0), (4, 3, 0, 0), (0, 8, 0, 0), (2, 2, 1, 0), (0, 2, 0, 1), (5, 2, 0, 0), (0, 1, 2, 0), (1, 7, 0, 0), (3, 1, 1, 0), (1, 1, 0, 1), (6, 1, 0, 0), (1, 0, 2, 0), (2, 6, 0, 0), (4, 0, 1, 0), (0, 5, 1, 0), (2, 0, 0, 1), (3, 5, 0, 0), (1, 4, 1, 0), (4, 4, 0, 0), (0, 9, 0, 0), (2, 3, 1, 0), (0, 3, 0, 1), (5, 3, 0, 0), (0, 2, 2, 0), (1, 8, 0, 0))
P_P = 250; S_P = 141004; TMAX_P = (1, 1); D_P = 365
M0 = 12
ALPHAS_OSC = ((0, 0, 0, 0), (0, 1, 0, 0), (1, 0, 0, 0), (0, 2, 0, 0), (1, 1, 0, 0), (2, 0, 0, 0), (0, 3, 0, 0), (1, 2, 0, 0), (2, 1, 0, 0), (0, 0, 1, 0), (3, 0, 0, 0), (0, 4, 0, 0), (1, 3, 0, 0), (2, 2, 0, 0), (0, 1, 1, 0), (3, 1, 0, 0), (1, 0, 1, 0), (4, 0, 0, 0), (0, 5, 0, 0), (1, 4, 0, 0), (2, 3, 0, 0), (0, 2, 1, 0), (3, 2, 0, 0), (1, 1, 1, 0), (4, 1, 0, 0), (0, 6, 0, 0), (2, 0, 1, 0), (0, 0, 0, 1), (5, 0, 0, 0), (1, 5, 0, 0), (2, 4, 0, 0), (0, 3, 1, 0), (3, 3, 0, 0), (1, 2, 1, 0), (4, 2, 0, 0), (0, 7, 0, 0), (2, 1, 1, 0), (0, 1, 0, 1), (5, 1, 0, 0), (0, 0, 2, 0), (1, 6, 0, 0), (3, 0, 1, 0), (1, 0, 0, 1), (6, 0, 0, 0), (2, 5, 0, 0), (0, 4, 1, 0), (3, 4, 0, 0), (1, 3, 1, 0), (4, 3, 0, 0), (0, 8, 0, 0))
ALPHAS_REAL = ((1, 1, 0, 0), (0, 3, 0, 0), (1, 2, 0, 0), (2, 1, 0, 0), (0, 0, 1, 0), (0, 4, 0, 0), (1, 3, 0, 0), (2, 2, 0, 0), (0, 1, 1, 0), (3, 1, 0, 0), (1, 0, 1, 0), (0, 5, 0, 0), (1, 4, 0, 0), (2, 3, 0, 0), (0, 2, 1, 0), (3, 2, 0, 0), (1, 1, 1, 0), (4, 1, 0, 0), (0, 6, 0, 0), (2, 0, 1, 0), (0, 0, 0, 1), (1, 5, 0, 0), (2, 4, 0, 0), (0, 3, 1, 0), (3, 3, 0, 0), (1, 2, 1, 0), (4, 2, 0, 0), (0, 7, 0, 0), (2, 1, 1, 0), (0, 1, 0, 1), (5, 1, 0, 0), (0, 0, 2, 0), (1, 6, 0, 0), (3, 0, 1, 0), (1, 0, 0, 1), (2, 5, 0, 0), (0, 4, 1, 0), (3, 4, 0, 0), (1, 3, 1, 0), (4, 3, 0, 0), (0, 8, 0, 0))
P_C = 230; S_C = 151444; TMAX_C = (1, 1)
P_T = 165; S_T = 107185; TMAX_T = (1, 1); D_A = 360
TA_B85 = """
Isa)U3Ln11Y(7ga)GxP3K8Jl$=gA$pRJh9E@W!engrlRS<i=s(DQS6NXO~UPsU5YNw<UWq3a&Us(4yp4)g9)qS|NLZhy8oOEBq;OM-EeX4i-
t(>4g$1qQbo@mHU>!KH&k(OO9fzw<5$)`6xy>5lMYHTN|&^vxY0o!AIBlT$K@uKR`kjL1jm)=qv$(IUVFC28Ubak`K=}h`GAnZjq=pQGA{;I
0nncb>^t;_uT|uTvL%N@p|=E;`9e9X8Ugusumy(?n25Go26X9p=1@!CU&16qy4|=m)x@Um^cH8m}yc@Oha(NyQKi7b%$WLMO()#jHLU)({Yf
{b*jP$<R5Q&oWKpzTXLv#ADfg8MIh?j(KR>%J=k;oW<bVFI1deu=BFMx;$=9jgxj^_QrAntI#P&d%V(M3N6TW{(cfMLtm7m7b$2M*oE7Xi0i
B8q2=2P@UU@lCvs>J!8FX#zAZ%#Q&iep6=Z-;s&1W5VX7AP{@n1^KdzWA@aJQXyX|c@~H~~U+`BeRh63V|Zi$g$~)^~-JH7>oZl@u@0Xs-Wj
wxY&QX2k_?z?#v-NfOEfM>?El%t{P?+Bg9R&pw(hWW(F_dlRbH9f5HH_Y|Zpqy-WJqQcgWs&~JD#(UE|;6p690X=WF#Ph#&;V|*Zgg-a{-iP
sgucaY>B{pW-`c`x+em<)U78d~zk%3QVF=qWt1TCJK&zShtSxuI{yY8BwB{X5%r{Lu{0KcxzVjJWrJ18JeF6K5@w`Y6w)-`vs(QI9v40k37p
S71uIz~wvi~?&9F&fSak|(zZfD5seH~^=uJ@^@h@T{jh-S9F6*AwMsv@e?V1cO}5Ax7LvS=_`w%CAmnJhFX;Q9AR`G?T6@7<MV?>No(DbwN~
{I{v&K_ETMo*r~?$@Kk_jBc;J7#9`_|(Am!+owzWp83}8M7t!8!tlU<ysEm=cNyz
"""
CP_B85 = """
CdP>{)VI_4LsOt(43(g>L^E9HI84+}6ycrDIi2rf<D7?s{=2Ov2`3<G>k6tiqVCJVxfHsA;etLK%Lh9H@A}6-cHW*8cC&`CWkn|6Tq{W(KiM
=i{@dHkh1I9HVbx%{+Oi5x9|r0FkV}nqku1gn_a^^4cnSpm5`}e97su-@u`sM8=HGeaK5?|F*l1~=7YLNK)ZuvrCJ5h5!1z2@b@M~KSibM!P
oaVw@J;|0OtAc}5jSG?H3x-d+GsB(=^;{QGh=z`oo>f<n>7D}CaP_VV_oQ-7?pGaQMWLCEd3bcgP0{l(U@~xU<B}Y*?&tc5FTxaomWQ}DF~q
5raZoU&|J)lPF)ACCGLFZtZPfjWuCKn0x!$Ri|=rm^_DmxPUIQon?Z5q%=<hteXu6}@}45kIK|h4eqUyIsB~7Fk*4q4B5Hg&kHRoJhyuW4v2
>7#VkQUwHd_|$=9OM-*>JtEzCf2$CL+o{yDEsiVvrX29x!b~UQN#dCGC;lMIoA5?(-3O{4Z-;@sCBh{$F){@U+whK->pJ>g{>6*dQkETq<Q`
%d`?_Fn0QsgHc6d!NSw&L@`A5@MtV0tiK55KXSq|1SM_VAa$hFq!u14`QA`86FE!w5j^T^+=T(eck0WWT;;%1L*05M1+CL=cdg?UkYa=c@)7
IX)}DY7o8)@ZlB2I11yOH9wgZGd?j_*&?cXka8rfFOfJA)cvUe?U@|AUq;`t7>b!E88UB58Im+DU@{?`d#M#InzJBj{`zX&}BW}W;WuFRRm>
w7+US+KGqbLbHZjqoJ~4Nxyk8z~mHi#p{}NG#XcFBwVK(=xV>nEjJPCb+~s^;VesCI;-An_ZS`W_WmbY=S?^X<;4)OPsTajRIdpbxshKp>46
`MQKYW2f_A7`o(98F9O4mE#-~vE2IaI7IKNgptgN-N%{nV+K2h@b1f(R1Nf!tf~%cLVd^L1Cq}$0c71+<OMp^biHpW)+_M}29Vhuz!AmCuQp
Z_9Pgbn)ruR@dcb={Jb){e^K<Z{}kqZG!zFXDr_yG5ZBj_jaP<+ZuU1?Ow7-%?olOCUW#p?}&&HW+1%CR>Q)cMLj{E%BwG`%MsqoZuyf^JcM
UjvuVEBjjm3_IoGe>ZX99b3gM=1r4ThD7Nlzv(AGsD5RT`qFyG;l9`8XVkgPD_XNs0CI0IPSI;fKufo;WoaQ1m^3H!&|D7FZ2fYozw&Y$I_>
U4+QtHf2YV3BNmp=UL3f29Wq1myxRNI$6f~M4e+=5@(1H;HCB~hq`yzVuQ(OhunOG%jg#VY#y!Dh~CNw9pw>yCFD#0y`5y$HK-I#DE+l9u3F
bUmY()Ux^8DKsuqHrz3PZ1~pqKSw8j0FMX7`TZ>QQ__=5~?Q)@M*q83Z&bb4Zlm$xE5>hU1PE+{})(A<@GSNH&?l!73c6E>00l%OF-0G2Nb)
b=8WYif_U|Z5H_Q(C(e#siulV3SxS-FxjbHztFsDDxKoLF<z#b1rkWcs>r$e*ZgR!@C;@si(NlM-FT^|2rE=^=9K9FckD6?TQzWIYyu=gn=y
iGNAE(TDLMKXWu<yFm2otmZ;ra-_1FRN__6V(+ar_GrPi23E)E-bJZkrz(C@B9RbWj{3`qC|<(-UjrN2nd52~aeBQ-uGy33dWjUHxWriZ(t$
9SbP`MD)bthn1aOw1>iST=bTh0>Scx_ika`6Sn@@UIBX-<GT-m*bNgX|5F;bNu3rU;n?9t&QiJf!`yeISEfl?qOBONj6k4DA3a21<Z2pXC;@
Y>9Co=C(v^YNXM??t0<RDheq{re5)s}LrCeYnrywCGR5@Gk`X~VK$?Ain-4-ifw)eB=XJuw?&}vAP^9CIpD;sK@cWO^WQX;~_k_;&R3r_nz{
^xWmKWx9>6SpXosU5til7>rnzo6xi5j>=;kA#j2lEZ%|??7DO)D60yJ4teKQ$oaRPJQ$Q`?mn9Y3v)r6XW7bqVaeECi#Xa0jPn8*ri53<*Aw
&0^pGqZCWP}Ga2w{jMdpb$3{sfSp0O`jq!|5DE=Xk$q|bo0=`o&T@n#KPfTa=P}NGdVP<bTT^|dSybopU*ajq5$0y?;JAG*CQ*USZf_gb4>_
nHQ+6mG)JC;q&_KbhzwaA_f6Zuuo$0uk`76;h<l4<ryK?&R5Gj!#N_@1fJTzClWraI6nNFrr|!@=n+r6>W7yy&>peJ%?+2hu(=1u+Z-e~)73
=>BA87!3i?^x7LoZyx9xCFLjpztxqEYguW+i`ZY^;w8Jes&aOIbjkBLTVjK`q~Fyxm^o=<OW}kl{|z)XiWL6?nV?v*O4*FaL6O#bBQq-K=R6
DA(q2YWH<18E0GSGUDE{eR79byUBQ#?GL-3wo;}a2z<EKO7+g_P4$jKuZJS7qe27C}$qbUC3f~b)0QN__BJ*b~s>Gy<%rz9RS{oONPt(u4fR
5b==<~esu<B2Cbg8jbdw$o&KxX%}wroxOq29ES5u1;lM`I5lX!rHx2;!H|La|tK_?N-`O<Ev-yud?qI2d?lX`cO3y?Odd#K!r3%yvQo+FzXL
)8vH>h0L+uQur(=$hf}(OTzFs&(zV6?(VhNno-M-FNBl{L)eCmy`6-3FC;*VF#{|XAmI78omIDK8(#j9gYjDZza%{1tpEfm}vC&V`z62k0vn
PHsGq6>D9bCsMIvZZ=Ipz)XN#6~Grd+Zji;#RoNR@Hj!@L2Y;wb)@@8;5o49#>v!c2l<ZX;KmVwcL;!Hgp*?XOi~Ds(3z17+hLVJj&9vsgf^
&%P)}y&|^VWO=?=3v+w%ofip-#W{Ho_Nu+!J4Zp9R^rGg{}h37vZt19x2iZ^v}xEoR1w)H+*y5}L&F(+ZKeUqkI@tqypObRC;~v(xAkX#HKl
AJxr3AhkZCXZB=+Vj=NG-kgk3DFZNObzbMZCJttbHXe_;vU(n_3yvt(6mnO9d8=ZXL1lcxr|Ds-;;_QeWxpps|8lglXnH5RDuZyB95OIsNm{
2AM<xN1$NouU1(h%D{>d9?zR@vH87SU{&J{@+8z-)nhA<~}Z526YVdDWWvap=bc;u!Ly&GE0Yrx()g=!19phC<9@QcQsojo6hQUCXY`D_M(B
4Z0a7gAQGg%EFgAX!)7u0(diOQawz|N40nkR!l|%@;At;N{f9cj+TT}J-L4HJbrKQi!w674iuzPAhsh}WAypI_<*U95kN6v+>$MOL?|l1;Hu
z-VW3<B&qJ19P4vrBxwwy620JZ00lk8j>X-#Tc0?4@V%T=JumAwjtg+6v~i|za5m1$x5TwUo(C<6OaQxDf1GSib&3|=cK0*t7DMnUxnqc6|x
s=fXU(<K~dasn-G8YlUL3s5PN?lg!mLZsh@uuqEw?o{%%MKH&EyGFcbMk~Mrf!^`{F(>)o;?&aX1JJ@WUHJ2|cE2Va+eobqt2z3W^7CM@bNW
T|`dY{-z$g3__KI9?-SA6%AbBGzY2~EMNcSmw_h?Ua9$G-JY1rG#$yVrl1Sbvf6r6@Zb;Ws@^Q=DYFWJ;Bv!z`035vL+<M!1W<@sJ5fo_3H1
t&r#M|&Lgh62Azba(V9oXj=f{>@6xRaoYC#GsSG$B=$%oEuGKx+jpgR|z1@3z1+W+MZ5uR0bP5o@XOP7|DcN7of4qSiK;*HCr;|yeA*TGVsu
%YV%9BaK9<b;ipiA2C|Q6ibs)YESjw1@u88jk!v;E_$T_9+pM@sscba}3_6BeB@ulC$?L0|k;tUDn)6Uq4nUN6x-u!iPA34ff#tg#V4Trt?H
Dij)kjdQ9e-e5+C|o6!7!HXh?(RSDl+{mb0+L2+`}(9=nTte;7`bO2CqGJKfBxaTeT7tk|JX=&2R!hz1x$XCIS4C5LsUg)Sr}>2=1ELxX!}h
6MWcYTi~fUS9RCYsSO%E*{gRY&&KU4V9!5g_pN2kW3bQJ3^$#=Z=^k3R$nS`J-R!6zX@J{(j^3dlmAiSiHiGcm&hc0J>VpHAIdq~+ym@k-kJ
~GO3(@q&||G6k`Phvm(-SS{_JY`wo*=d@J))ull5C)HA&112E70erjp@aBnx<ZYwuR)*Qksz3ooKQpZH3!YZ$ratA7E|KGp8{DL(-Z6(s(H&
m##l8bul)deLaCc-AB=UYNuUKzbn^(Kl^$qDJ$n&D$e4cscbZpYwqgdfWdzrF-X8TUol~h!Lu>@=~~ij?!B}>pvs-Fg0<h_yz&4*@!i%<8Vb
p9)&XUG;x9h`^X^2WfVge&G{n%8Z<z(O(ql}jvIqK`JZTqlx#RK;Ov{bF9Eek?2bLpDGnmn<Icva*O3=V9Al)765{a63~f4S-yPzWwP_fu6-
H4OS|SDW9KuYnda8GfX^jcuM~1<LHS!&xGI?B;&xs<qNrcF;BL6DOZjsTxx#$mwX+R?VXXBYn7DddG+uZjWKC>GH8C%pLDJ6v?p*IrPIolxb
U!TktM}6J3aAoM2xQh=6xid<3l_CA)Dk`hA(s?r`4EiLF8eya?@y{7B=78=4hQRNs_V|n;0?$_ax;L2~M0`Ki!-xBAsAqu^DI_1~++*|S6tV
bDFChTZ^mih4jc>sYsBOF1|NWda*{?0MNI6m`>r9fj{k{ny0E{XjjqxqCf#er$uBkRP?;{}Z%uA;JQe#!m7B7chP9Q=fOAg13uVAdAqfyXL9
IeXocFboC{w5fsdQ^v*b-ExS#&q5{DhJ^jlwLIMK~Y}&hZ_|q3^htl-5bX&GpWWP4{5JJ9KcCXx?&0z^ZcxSoZ`VzE;C_WncoEl_u928AP3M
Ui(H?~#%+tSq;1h`U1Am^{&PWNbtLfSa3}<GsvraTzqFK)7!dQh{vI?as%mptr;GLARJY_^9gZgQw6!1s{(BiymQ$+ksI!tV>R=nAZW~+eCP
}q_TJ~=Q$O5<^0QzVtcAyS>L@mCcu#6)<8Hg*bKJv&3T`_-jk#pw4A9#wJulIykqpkD!v39C*MU?AQowTsrbq}b|E%9o-A2?KIAhXdEY)EQ8
QF>DE1$-BhtSa9qZ6U7X)W@vA9~pneP_YDye9641qv4@Vr0hl=o2jykjp`?KR#-@V9}5V-$t|$MEtu@O6DwbjBMD->dgg#geht1cYC7wB9|V
CMZt$Hamb7<rVEHc#e_$y;-fbcFIR>8@N2ELa9|5h;>^LcP>qG^D+i3!TGWf?Sk?5S$YTseps;uMA9{`E7^sv-@9R3@Md(i_!bvVUwqPXhok
LreeZQEEQ9vz+%9)~*)^d-&aI{;CmIETjfvxG3(!fYW2cf=_k{WGk%WxMlqYywv$^w2svkpGNbT%Tm|N{7PL4~`!9vCb>H1oL@u(`^sP9;F=
YWg*jK?bDng%HL=a>mK;Zz;Xno&>S13L7qZ5xO3#k8PvT;XLHEA=avtv9{UE9@;(0n5Pq*%9-;S>z5OaifKz#Pj}Jb2kpPt*{P`#=atlcpaf
c|EWG_iHj&vUUYjj9D#z_>HKWiTTOtkUP?b!_{r$b=Pi?(=)&>E7eUUmJXH}uJPF&_UL^v;=VL<+_SC|=lA6ZIIqv#Um|{LMV6ZHtmO9go_f
Yz<XC{FI#b;2qYh^Cu8{369e>hWOiG105aAkHi0aXBcx!as6Sk0Q)~Y@SQ#a@LHjl(;xS)9qLKZFY@o|qGeET6GvinZW5ow-(?A>Uc}mR>lY
pO;-YZ&{wt{!>ScQG<T?1!{9@(!2Zpj<vma}#9sP`}lxh&kTdJqk2zybMvU=~yB6F>le%?^(muDQMR+m81apY=X6w=tverkKss7*S5c?ohl2
5j>jJNCBiuRtKs<xld1G2#)+y*;9>aW>mnfNX{z97wI_<I;;;;y|GvGt<QDuw1_s|J?YZkbYa&upBuFh`}p}+*e>{CPPhX3<I7Y2;SQ-=SEO
%$1WTvPYA$9BPSk;G+;hXe+}!$l8a~Gt+pk(kVQTm80G)-qnu2Pw8dtE<c&Zw5YArKr&6&*Wmx5g91kRtpY)jzrbODm0AFNqExsQwJ%;)Tdk
%GH3LFUO^`}DM{%uA9k%W1Tl^4I13w4DujBVSk+xi>@9{n&g#Af3{O*}&4I~{Ia5lg%7_uZR;j+ZGM0@$bE>E`kI;&GP#?ebhvWh7ZW1^4{f
Bsdl)907x*I{2N`8?Fw~N;LICNiJWLEACLzzbZul+Z+JC6S1-KIE}$WS)5({Kv-XY(%w+PIC+D5v1uDn^Ff=+_TOAC;A*5d47j)5#!GZuscl
pJ{Dm7AJX7{pYE|%+U4<YHR=K&5EEijgxFPPIH&h$_Jlp-DYJ`%yPsY^SAcvnp<qL>6R*TMJuNoWl^{UcEgy+_=YM}LmDqs$C&JI5nK7yQUZ
(bYoszU#Wv*{CS&%FM~1`>fod^EPMz+(lyW>g#XH`bpD%oRRT!P~ySr=|NH-XwU5HT~1$3@{t_zBxRND^-IB-im*0Bs|W1SQ?#|gV6t+$5R{
nKI<sokxjl`ic?QV9T&%v9Me~5-!p095q}%}OxTKpkk)kfv}00Qze~F-SSJQUdHw<O`J)^C&d}w@*{%TyN2v!lh^Z9D^>rh)BUGIGMi3kR(T
Cc^y*G0OQUA?_UNuCeNmcMAh(@(OoSz&2aCf*IDwUJpJtu-rgoy)W&o=}a{eT!c_^TSpLqw0vVsf`ASCx8ufh@PxWgs#{moSdXwHoy#2U7Wy
nHlAS%^m+xL3zWhW*xpq)SBcF8U|z5jt%OCVyFo#t(Bo80IRkMpJ6lG$_q&v36<@9A1dM^_bQACZuCjW*&$uI0woxPVi+0-Nn<lGjlp^um(V
$F>9p+z4Alocx$hofbs7c#w3BPc;)`9nqBbBv*mJqoHBAHt%%XFf8UwXmgl>X}-q|J3=Sa+>yOOT!oo%>re)j7c0tIvY53LWx+nhti2O2laW
dg&km{f95mY^B{?EDWUk6&Vi{^}UDwfMm?=Mo#M&yh8D!x>cnRkj$17dh=0l?#<~V~hj758X0U)#TtA550;qwlNVB0T|ewX+v5;&vF9gPpV^
~jT!s${{ae9I6dLo8^la0!%JIlxC(56le>Ev{pqfEk*B~BE3$i1gpmBLz~w1qL+_XNXBh{W996tVzkMPM7f5T1=M}2poK#y%6>cCI4&Nb<L(
h<-n4aCqL!4(FgGE&WmI!cDDj5+twBSO^zqk5p;czovA8oQQKj3Gp&6Hyq5k=TBNOij8K6POatpd&`gnGg~>A3?J<rxo(hAhRvj9Fzbyt09K
Y?Wl0<Ia2jur=u!49kDPYik5G|9>nE`H`vPM|j`egcKuuju{Ec03wBR++V(Ja>ngPYdtvhGQNoVvV*1>2LtAWS-d6q90hVK;4i9!WeKECVDs
y)B^d;?=GzLZg9f7^3#=%gXsoKMGi+{&2BBFQ0`a|}dD^`X3La)3%YFbh^69f>Kn;ZW7#RVwCf0x$9aVN*0`ELyDrcdd&MFZavI8?20N}D}@
o+-9IyW&9b5W4bB5GWN6O~(x_!wa;9yOq|86ISh_>T1#OSYgQGdP21msA)WJicgkA?BNyr!VpV?z9O>n*f7}pRNfPik^Yj@fpgqvcz0oy-1?
7d4hJRcyLk}^@jt!oaohCtTN`p!0K$U)c}>Tyg-lr81rO`;`SS~mURhiyPnr32Hc_;q^7OoLKyWyMwq(TtpY54;6!K;cf98x<0CPtgrXSuDu
2V_S~jBK>d3jOM#2g0zJ?1@)6L!(`u;jOfX~TBKy7U5ct#4SKD9z?)wZv882u+w1TZJVZ>WqM>Nm3jqi_2?sz2nH_Za@3kb1Q0xVgKy(3`xb
)pStQE5^;UZJZeYc$)1vhcRQCKUn|x#pt&0Sn3vEt|RRi=PcOWBwCVQNXa|hlwbfjQ60+JR`V4X4n6X+kCrBe_i=%G=M<c6^iOfc3t}r56Jx
miEJ?hl6Wu0)*!{f{8z7mAT$w``4w5PTom__E{QqrY)y*&V6FDnq&|LEu2Ek+o#7kZV6OG|0J<5rw+s`ZO=!=gR0GXsnUkX|sYuO&^J)x311
#=^q$z9<W{L1`oty#xT<wPS=1%6(!3g3{8(|*kt`*asWC6sZ@yj0~4<Y>liSXgMjmzhcz`?7Fw=j@I2a`ZC*UP0ggU}pDU7t9A2{NY42a|Bx
IbiH!M(hb90x@iApnf8Jg{!Bh+w`HoNkc9s~JV{mKL8u<6go%z8n^YgodRu??X*f<(R5J{p+!o@V-L)2TcrH;i>&2vl!jWdF?am(#k2~pFq!
$3<bs*M(8D{h@=}WZQlCP`KoFgCl4Hp3x>ZH_Y@GiBa@1hBr<PPrWYi{b{yB7f&Exb?M=79+e5R-kT>5VpOJA}wwZ5IImU;P{A>I*dlbg|R`
w<KMs{OBU0@D~8q$o0O4YiFq;?&-wZ&%6Hw2y*S@j~4){B2OX99+H23v@|wg-Vz~qOHuQf*A{+>?sAI`msUqIF*ViwI)UuD%oacz7Fs60XZ5
0lDQTu=`Zuh>{cnFrSmNduJ6n|}9IU~VG;3-3?d#{#a~$0PXO|WuUd3Q2PvjpouV1G6>=_O0yQrAycor3c4Hzyjooo&=#3vJU#TGvnf5~oR7
7ZX&jSGdH9Pc6<E^gBfgXy6xOz~?L2ZA1kqlNBNK6Hnu(nGs4KP5=aTZa||BpWs}`EtUJ%2fk4Xgb?L^+&y0<`x1XgT(|--M-yl^XbK<Ch)6
X>Z5DF76A<V<ZwlB<<`{HkBXT=JcnR*0Lmv7e0J?oyW_W=tho&>(%bd^od_sR5EVN&<%C1-0F9Y1XQVnA+<)JEs(-K*9$?r)JUxFZIe^fkq`
VWgS9NNWvK13=T=Z#&hjLT>Gy5Y^;%_cJZV<Z_5IP>15&OEYcrFzol*A1_EaIYTj1>+n#v)gA-h4b9Yo>)sIhr<iEEhNx3`9I}bnoG&D;2x}
bu1B_^TE)tN)-wRS3zN%VQSvkq7kC`^rJz{)>x_)2g9&-dpY{4GTp%E$Mgbf>t#wwq!k61x7%W2DcEK~iEG!rY}^3TNEg%<1Icu>@<5-O^Ys
hwp_IKxC3%kJ-W38)nI-=_Sp#dy$zZ__5f4P211xbB0XYB@L~xzNo>SEAOPW5^OzXqkJrw|+inV8S40XZ&8cr=x!_|_F*foI^Nb<raFCErqM
x+O$RS1E@mM%l`6c#H8*wi{g*U^pC5bJ@UN?-r)!W8}F2UVbJ5=*vKZ=c3~F&3{>qh=KI%I)%_R7hgNY_tmenzDwvnp-jy@=$R+qEG_+j8`u
mM^}F0vm9(k6!a&YuTu^eNQZkA(RCQokal%&krel%2+K&Dpmo*ti;y~+r?xAqm5vnp=@rq(4yt?8?(4aelE5$`>7PCn{OWwi^VacHR2V!-`!
seeI5`*G6#h5R_AVaWEwoJ_-GQf(w=HH!fE51<<RniOsK{6JV2Uow>dQz#4TKYgT!e?{dDsvBZoF9c{IKb&BU}^40oq6^ucJg-^6~9fjwM#A
vQrb~pCh)GwE?;4fFkQ=Vi-qpXeAT#3$o0B?dUdJW@RR{%Q%X2TqYCw2ZP(JEzN7%m3-|8b2~S-?xz#`dSIe}k-SBnC~*54N+&AH-_{fSjih
y}Ann8fnp$|s=wl1H<-!yFl>A1C;0*s=KgH~NiMI>Q$NUriWAEkBJcKyJ<eQTHbe)kCuoe^l4|v~1Kb37p^v!&71|qJLY)}*be}hRBNm1lhg
^5)2k30_H+pQA1=GQQd;{Ad`T6PH~C0fFP`V!5>VWv|+=i3QLMs0u}(>Cfr63X=0cuX#i@wj)+QEraf<C^mly1G~)YsZihMPV0(B&^78Sj`f
ymw^@lz(QreFjEGCAMa=SYZ9eOi*cqJjYOy;LMOkl*(_C!5~UNjPu_${CD>NoDwK2p$N>`)sTYq%?ZL=@B_1-#(3aLgDb^CT$<~T40*6ZXRl
TvSZZLWk=Mu+)j)|=KMvb!_{pKBG?w46a64ZSg3dQ@#cLGgbGyQIw$&|Aa-y(im|Hr<0DQty`ew7PV3p5hwTT`lZr9+G`)~=G+CdR0qq!RDK
f1p(x)z_Ix<2voYdr1%N67^ig7IxP$(?zUfbe4V~;BK4}`IB-IwVf*-mJrd~RIW@zzUC7Ak(x|HU{58zc3oTKS~f*`{1W~$3#%?sBo%7N_N#
!~Om52868{yMD1KxZr&!{(xP5roAFd1$pGP0ZDxV?Sie7Tp1Ai@uh!N!=*YgL7SUVY4zkT6%7YuI^2Pb<%TUZ;`w=^;I<6<a+IS~<Iz@Le7i
7!ogt3T$m{V6gL5WO_nkP5;KueEaP4#1TXr4bF6{?b~qhAslu1mu5{<%n|;3I+QlF#K8oyj`(87EiC0ZxIH?U?&>n^PQEdGQh_Xhpe3u1W>~
rVSFd;6fNwpTgWKc`Vj(z-!0S-oeyr}DOmMv5<|HW0a2&2#5oq0Xqv)R?YtXq9}xhvd(C$Neb0up%)`?M03?VIVCbJ!V6JMS2JInXrs*%>5H
N{K(i0={i?;G-Rg*KCgb)|VCpYaW4_R{y3%(m?97zxgV7^9qRAZ6qSf7$SeB9Fz1Se*g?K6~8VaFZ@=$Zp;5COB&VAY_YvU70=1#&Q>)DQrm
B<XnQLjvxmo57bTH+T;%@+kwn=ToPlr^|((+Zqo7bpd!*VuX+HbZ)RJVu=s;@9<})8ih~=4fsbwT-gu!9aK-7^cw|1<Gc{~o3Ri2Qz^>(NHb
}6N)^LuDv1yLwtDEOjKf)?h38~?n;Z}RXNa>6w!S#ld2iDy56}<)Z*?E#J|$`ZT@2hGnVAmXA56w)623_ZVAV13WDW!KB8`AMtD&<5G>g_44
h_|b<)DReC~>;Q7hLWR3Sbbq&1`94<Df+|MB)wwa$ZGju-2kWu)&$Bh7JN_H9}ZIvaF-!#Kd|g4gk+V3e*fYDxNA`FI)!=B?n*Q5{zIR?Iy;
U^$q!Ml*Myt`e*q;$V4;^_fB2@1O}rrespR|qz(IOUs?B6XYO<dnU!u0{+^7wuC$&`N#?)yatyAXIIzxQ0ADk%qgf2$@cAB##f9s(!^|oS@E
)HjYT%r<S)(j&4EaXQq5bis#72KV1`PjwC+ZlWcgF-IGx7`pIBsMt3M#tPi%TyI0Lw`Oaa)a4^vX(73o~@*$3V&JPof0%3;uxm`|5oVn>fH(
3;cyV2T}1wM3<hb3;$>0zoV5&EKhn+3iNy}i&gw3OH^|T0Nhxvkj`nS)WRpJ-mtSt{YHg{`M5KREh)3OLC9FbO}Do3axZIx@(u1K+MMOH^Q<
RbMgr2o;wKz;uz1jSZMJ3l+KfrZ>{84f!}jV6&BbOAmm_m6;CLq*$n!@kJU$VybEe^rkrB*$DJ>7T?{9T?>x!YOkf;O2W4iG1`mZOscUWO?V
GDtg)H9ZbciwZ(yU!yapDzeWG;qLRYcTD9R^i=Dlt3r@<*f)Wn1(hUqi9x~-6FORawSl2;5Q*7p)_zQ;bY#0UF^c*OOq!oefu@#fBpXeMPCT
x)h}vit~b#1(L(+e&G5bz7B&Mt8qogrC$cB-iaW)M`&?sD=d9hd-+cbck%Tuo^j7Di$p2mkNu4}wa<!h;%JU|7CUQit;=24`Q_1HY+FTojKF
`ktp^oF#@MY@lCrDd*bnio(%O*@K(HA}OEuzx$qi>Z-J~eHVZ<}qiHkvpZlcn3)S&0w}74)%FCN}1S!bmg2U@_g_Z(IO#-P?QIkTOJc6jyx;
-5ic)N^}U;OG2?GC!nvq58IOM>H%Wu{OndNEAQ<uAjF(xSbG$q^}^DVtO^!Z(AFj#o`t*BP|iV0ImtP$RnoOfRP1IyW+~r<wKs~Wa&Z&+xMO
*FQYI9wW7#p9P7?hHT7gVRA{s~Xvm6ZH4}P@MfNVIPjlTK@9IauSCJyng6MH;b($#^mY@PHJu#18V!jLY;9B#I6KqIuiM3U_{Qc{8@3eB0P3
TMuuXA=Ro==s=fF$OQ_!`TAle1hp%-V-Zty>kCp`70&|&z=arP7NxNHB6LCs1J7*Ru{Pm-ob^sQE!-x5@7ff&LNJl`X&XX^nNj$JWxJ|iYP8
!+T`Bli@&o{1*}cLa&~M^skEzA%urMhCIl6zSTJ~N$p8|?^eInC0(`x%!@~|D*o3_hC-NE??Sp4iZ6S^(0`xE~01RPtcHM(SPYJ1Za-EA8ng
i(fngPhg0-MvSP)lZ*2KpufBGw3MY)YdO{(1<IAAYEOc67l^jk#`;*!^2GQgXC~NTg4|q$UB2YLb-Hw>g<q-wRR1_>aW8A(U=&@e(a=>vb&X
U?Q;4tKTIwCIKDgK#c%yFVDR}U`elXbPc|@<6}I|z(xI^+v7*0Y#8O73g)IJ0M4$EqF^2Rv=-%e=mCX{W;vbSb5XeEB*a2=6B3(E`9&=A8t^
6nm1J>JA}iPUIJC)K3PNLeM|VG`#ygd7kD4{XYqww4D&Y=D`z34kiW(h8VT$HV^`1N!L-9jsUIGxiW)72PUo5q_PKMRu*oZ|XP65v>gjLr{k
Ynt&l4^2DKZ5;;yK*kg^NXj$LqOvov#KZ!NF_K~wjUF?NUX}Ifj1W2D=qR&Mx%0zfaF<axep35Q`rF{Ld%6ED6&@ocOt$)7610dO}@^2(2T+
_Cou{p)pBNko%L^~k{gXB0VN$`Q+PbfC;?BA(m?a0atyKH$|Px-mj|oC=U<1C+-8LzOHg|y6*cQqM<R)p?onV&khbijm5-s#-6U__1gYr#Ez
O9R`V#-a6D1E$d<}Nk=_-kWcmc9=7re?k@5tdm@x)nEOB0Zy`pQ~1<pO>s3kv&w9|yNsR#C4);XhCuR@=-BD^+?s+oSf<;^3SC-=7MJ(j^D>
@!;cluKM>5RHt+vPx2xm&zAuVj=~av*abcFYlER3Tf%511->Ve%mLD7Y#?{%_X9ouCCLITGj`cEH$E8n%jq1jLoG$?CnW?Ux(XWfk7K0|qfW
%f$((otLUSLCIx2^5$=mAkW|6c9ud-q#0{f?Tvj5Kho7^*C3%tmIGds#@A08viV);7CIQwK>Hiy9#DkTCYBJ};uW;Dxc_>{69;V~B`9zS*YV
;`jaJOd~Wos922+3W}<0gN*<u4!{~#HJ&ND7JW%y(zhSrjzZ+03{P3vY0-iFOgTy%OwFFKyG2zfSP-+gaEr>S_0x`q1Ij5RDw*vW1S>VL6SR
>Bn9Xt0L@Q_qeO?KZ2&o8r5xKxWodj7>|oOkUzYrXqVUxKW0`-%_$2_7x`01Rvp7bcgpRx~*v!ZbSqTGQKe6w%UaAT2RpG-m4X6|(YD1xvbZ
~5wT_+%jjuWyoz{gm&Em0T043|i`CfLJ&zy;?CBur{Z8t9eEjC#8GSX|))=&VJuzCnTWj3Huchb*uMrz%`urX)7+CfwlK3BNt;WiY_beOn9B
*W*W_%E<J^9uRQ5%2s+TKxrf=df+l^6-F+ww3@3Rz)yLq+CpzLEW>+jj>g|eW30Q*`AVH699?mbB;%v1XcIW!=wBAnjwHG^q^!!-b!$OYs+(
x*k2y2sBotqfEveh9bFJo7{x%@W1m!l^@K#coV4?o4k-s^&G}izKSR@Xi1DOEcT$^;4W1BDV9v5)=u-;n!pex(1$WPLJ5fEaEhjk<hfKR$VX
wG=`+UCd}G}?$Cs0jn-!FH=~Rd<X8y-}fk?!kp52Z=XCh@jH~PVcwdg5U3~ava^4|A1rfv2^)b*)t1WNb^{$Bn4;@{!kqxR98w@v^~qE_Y(V
R_45aduW$!}7ackcA1$@A%_IZhul8T(q}6xI@*sU@1Tepa#Y!jcUH~Qc$`D#Bo!vNla;GE$$Hz$@zR;HfCT(J0l(l{zmbW<0E2#d2p+WowSp
v^?vJCYk0sc4cr?r-ji6JH7Q;j1RP7w=u^|(3)nO*xx6)Fa8KFUCDBmr%rf=#or0X-M6cvv*Gmarl$Q@Tk-6?-#-BPy5pp9EM5(j)-|^K0A7
UrjN@eT*|}1q<!TT|Za7@KV^fQ6Ar~ks(gUSJxx}yPhfjohkX%_bx_gWnF~~(Is_U8aLn481+yS8J_T1*6X+=0ESnB{&8E9J50_<kvc`is~d
vI>EG0a5SE+5s;T|i?FhvGBVa2W8zgaf6@ZHRz<0<K3_8HEC4sT9rq2<qge-fxq5+KwBSg~Rz6fwo8mmTMFLa<6v@}P0D}VlbaQ&1Ip%hH=c
?`eFBQZV5<R*|?ZjWMdiJ8eCfw215+-a~9jrcZH0U{OYF2O9<BO^Gr6!y9c?*tiA#e>;;xH<zf@f87wiAA9e-hy0udS$-$BN;E%-`O4f13Wb
aC{G4?2?$at&r*>Z1a<QoE5b<(1o!24BN73oz(3oy%NdR8T;>A6RfOy;cHE)+>k)o7WC*cn$)_;qBMjcEdr2W^t97YUX28jgBy7s}It!ixL;
6tknNi5z!M&10BMCA!01P!d2l-Oo`YCHNpuwQ9sU-h(rdmKkR>Wir(Bqz>BL<PjBge4ZlFW4Ioj_9M;KWjnp^nJ1cEt=x6!{8vi>o_QBLuM>
69=QqH;G5xAV3;HlOJ4!X|Fk3$0!x_zdYT1UhRenBLi8T6uwPEBSUrOVt6`Bm648KdR+o15EsmTJ~DiOwgAtCBLZYHz9bTfz2*WK;_<UlJXG
{%H@Yg%oSW8A<qH-%CF|6ABLTGMWi8v_(&cO;>*S=6T~NzTH10o*>^B>!lEA#OTyh>bBLO$M05HdwH8?g<$f2y0fNe&)?`t!_I~KA$n8;Mgo
X-M-BLLo99ym=qZF>)&FYA^EMwiDjJur}5Qx!v*sBlm`Q}uq|BLJS0BJ9in*ON0&&~id*F}=M*%Tp2;d+?P?c!<}}+{tziB5@BvLl4FrNoE6
e`YzfCn@xzV2YqVzO?Y5MCSYaSOAyZ@P?pxCxHJ`p%gP`9^9`~xA+ttle9(^!6}0NlQkmL7iK`+xZaB$>HuyfJ!8(icO;>S7&Xrhh2{6&iYR
U2C5>6)Y7$PX@&cq20bV)umS2?@~qt_tV>-#7l{fgplYAy*;ag0s{A{`|utco$lL2?`crLPf?iG{dM=Ls<gF_9o97gDksYgn5i6v0jAmDnh_
9ckIA-#wR&Qa?;M8^c`-WC*0XxlDHSrv@Sp#@&q6GvDiIQH~Z*f_e#w;V`67ocU>Kc8c`B=qLK0W+DoNpF%04|EofndVXk>TH^9X(r3A@It}
12Xr1CJcmBQXA_sgWKVAGj<zYG+fofs1^(|1uFW1Y={<w*^$_tm2dPm?Q1ye)f&h6(=d6#)B4GBlee#|9VYG7~qlP|CVQVkLC$*Cd($*-iOs
K`*8*n}A-LiN_G%t(PtDUQR%rj}`@ij5LkuOb4mlMGuo&~6=9R5t5SYN#P{Nw68T!XdI85CNvfKuuMaA_3|{ubSF-8$$ZYVEYZ=$2~d<$%>N
jiw*Oz3iWsy+C;Y^0bF|;Bam8cC(<fSzU70yqWe+{zAcIxNsDmZH838~-3B56_oTfXlJejc8)Sj-L`!^7=hh+5#*BU?h{_{nifO1obs_+-@u
^b_FL1>tB<*t7#HiQNSH(4bp}(n>LteK8>86{pA$<9G$LML68XAha!%z!K7yKNW;`qn<+O(LQfZrIIT5};-zxfQ8o`=wbK92gnhCIq&m7h%f
)w<7oB|n8RQ%s_5AwL4QiSmXPN+Cgw+t0<k3~TXzO)0tlPHJhGp{<qgdLAJxxzlthm%YqXrvc;=NKl-wI&jK8z|2fSvr78b;wt(%As@Y8y0~
huZNPfW=ouhY)etJyx4m*E!H@9R(sbZk2%#Ysgw_L8R+-Tv_w1tvH|MX3l5{W@p!?l8;O5H<sP9r(ArJW-@0QjnTvbN%eW2`pc2q3^)ZE|3v
(fk6eH9X&2}~giQ_-#)6|PhQ8(At;KW$svA<gEowTy>*1)O<7TiR6(AqWTYCx)@}Z&)p4Y`L*7zkgiD{=HGe0%~QOdD?-Uc>Ey+u}u5YF+F_
BX4JvMp-WO@NaVL7<~$8QPIf&UtwIL2Ap{7zCf~|V(bFk}H6v2R>7)`}p#N6N_0UXOs-#HmB%2`u+pT{!eX~)vV!hfkDt&|TMEL^XZ6R3O%O
F25PK?v)Ap!<NzbYmFdL7WOYc(4mr&iV^pS@OFN{&|fSV^?Kr=uYOZv!6|qUZL>(iK&tti`JVr6b?Dnr^K6K>i}xlrlQyAprx|63=y;Bowb+
t^jh)%&c&*?B~&HuzD}bK4+6J!L1<xx9fFeunLE!KE;kl=iv|&K>3H6UIttZqeLaDF4oaFApn9Vm9~GIngFyXhg$pSNgj#&ao(tD`(!<PtI&
}__4XiK6gDH6#eR)8bIXTQH0m$f20^Ne#qw!KHBl_gd@Cd%K_Jt;06L^nlV1~D8rm}b+m}_l|B{3_#QaOtE#e8YATAC0Cla}%Vor>4=rnVO>
Z=csa(<n>`=fMn(qzYoZXh6!7)7|!M<oqZatC{t2SrC~ixP5Kw~T}Y^fYE3?zJEn11zxQ_h%Hsn!Wweg#j}@H6(&ep)z+&TVw_=Vmx{v5JJw
bXek31b7Vr=0zSxon|(4@Veq$lQH40U$er6fAPaoR;rLK}`ex8Fb4wS;a6b*@eCu&b51qKz(VCV0dLRfK`i(dkf)z1`bz~`Quhr{h+C-saP9
&A95aJ&4(cd5ix`?$l$lT!htIa5Nmn?IH>wEux$>y@`b2k%a##62!1PeZmk=XvuV}{dv3$u|-L%)pMyh{NzPa^TBSG0pHAOhN(M$}>sv7V0x
B*Lx`+%bxE!uYc&7w>j!B^urzmLLKHduBwu2$QFGvz8-mAUF%;<U<E=EG&SG?9aktmRKMGYnxiMohtA62fNOwC_iT%#L%nd<bO9vcZQAWPGz
hh0RU-xg0Z)H<UKY6-m!9wvO1)>{wbKRW_nGRv=GvAAON(*v@$7SMU;*t3Ac(o<9*kvup3M?;T<^Iy;ej#oF9K_kRS&VIO`1*!a5`{{$u2IQ
UK6~d{F_6IwT@WR3BN#hciNgc{yic<WjO1(CU0_jvx7{qRRKYRX9h0JRd(kyW?)0cTvPoEMBeyiH0Va#56UIMir-iAjTC1WgjexfTw(l2vmR
^)w#T*%-I+e6}W${G^L<oAX(q3SRWr;ENdo~En@!(Fv{!#FP8Rqu>K#C@A(AT;zfFtLmw6r-r8jHmRM6o&+*^ty4Yjh(?SQ@TaeyqA(B;pNg
of0awd+r5E#xG4dy?ThB}Mv;Sz}zr=ouo^D<@qsUHgMXAvZU5{Xrm4*{Es(F=RoDOR9u?`uD%W_};T#~%l;XbPSq(A*gJoKqhSm%0;OAk<qL
p@vJV;Q4W8q#p%mNWjM=j<WaKGbctERgE=7K*6hZJthbK3&@`<2Ok5>Pz^LlTL+PRKQZyJ2UZjnz>d)ym7eC%6A~;t7aszvKF?O5%xkOfYiY
ertBz&^ZROKADIRwf3@<G4<R1aw`n7>jWeNHu2H)Dzvg$2_(E+fZh3P+E_$O19T^|8a7F&r=(2`6@sSl=z?EZf46tHN-CK?qI`-!Uk1|I<Is
%g5_Qku+JG7_@cP%bZH#;?1czIE3%p)7R~+#dj@9FZkt2mBJV12MKXlQZrUH=*iw6d}@r*FQk>Djsx>VGI<g?a(^eH^*>)Ij=^~I00bm3Bck
U;-~Z99#O)DgVR3AnP%P2r}`c<%rJXbX1*xspIw`q)|w(7IaP^XNHEWXrE|H4#STdOQ(x_g-UXJ5J#5~Mf%qOMF?x$5ev5Xbh&aZffR}<L)m
+PLR#gs3X~+bt-5wk(5T3yUUG`qBG#>>o3QZC|9N3Z&=W^rhEj;mW9uvG1*C?>(S%=5Rp*|wuy*oW8;A|1f+|?ixV5Vpu4bor;`!UgQk3&sF
{G=K2PmG)dHiQA0Bag|#1brR}t!tZ-40OSk4OA!3NF1yA6wJ*7WvMFKnB@UreI5qJ2Qts)<;cj5R`6OGe1nGksbS#;GZz{qRHRS>9t6ElV`#
#vE3)r129^z*bsjE+vSkh4TFHd*c1DmM15mETb*GO3R3!ovf~}7F;ftf}*9h7Ohrm{R$Uz<gQE(lby&)mHMj0O@tW5^F)r`addZGId2rrOGA
szvq(hysHmJpmqX2b{XY)L#KJvzW@bVWwR!M>8H9swcU^4&%ZIY;c8((OyMW7L62HmI_2i>PhJ5LV$H0Lpv2Guoofd~dhW?wSMrMhj{lV8J4
K`&D`T844Z%jbzR-DKt!KuzURLHA@O%K1l>70U-hyO_rk7tsP>sVN~D~o(fPqlvZd{_I$$0DcrO73wXm~LOjzQMBmn1_D9}w#i+W3%41woi8
~x6Rrc_cnk(lKEgdimPZAWpII3%g`)I}ury45l+Cwz!{^bPH$(nK<A%JyiJQqs$223Wjf@8&9hqJerk&i2GKlB!qd>t2BO%&h@@~7#-QkIit
On5I58XPl^l$An8;-{7!5Jj{q08XYwIU=0QoFBq)g;*d|ID4Es1-{MV>m3VKnuO$JhEjZV2ErPM)2b7ukJO^wR{11a=ce-=2jo}R9?n2u{Dd
(pxYU#4jzf?lUSEjJso4N1VI2j2GsE_c{kO&yHlKG^lL{4pO!iStTuRbRnz=t61JYktSw+^7gom9um=N`Dpfxe&My`R6voWm~)Exq-alXF-m
45xMT6(b1$(9n`8Al%g`zP@!EQf6!0oe`gaI0m-ajGtMR0_$F%uP>+{YC%6IY|omG#vp*zH^S&LUpqgD-b(!1YMz-DljUfCRA~2IFGg+0OVb
oOaFbK?H>x@YAT6&P!+TZ-2v|Hia(#DksSb@l9UqpniM>%6k}oql=GZSQ<ofFrk*_Rl9~q`ZV-z4i#D>Z@6l~m#LN$09gAd}{kt~1shyMw98
6s#fcK|plh<pu!h`Ao(Nx(V*1fkKifxJ!wH!3{vm!AV3B;Mr10CF`?wcOI+bpku(96}9<}Ms0wu<WQiZ%q2_w(pgHF1gAUb6&-F}o8j1$T)Y
8E}P4wTD>9FQD~Zw$^G3$qvd}>}w@N7GOmI91)(vWW!ha9mWj9(T0&BscqmG@tdM1kW2L-s2mJ3>E7)3S;v=MH_(I^eBCk&8?9J}fij_u6<-
_(aUEMoNUzHgK8Qw2^R2(an`dmuvSVw0d%av71=ie(CkW4P<(BgCX2QPm{}C#(w{9~$(<HVi90Uo99>h}h`!oCXyc!HVWeZpD?=?E0Id`60V
H^U=L5gc4Tk@VIC4eODMSI_m^M=JNHBx;}ck&zo?O=^HD`<1L1lM=b?%LwnG*VBLhpBw&%|VJB0aT>A#!MY3+!&|D*)JzDk(27hzbE^57WHw
I902PSQ}0gmbks>yi*X*Ky&AO5-<7`bX|pNUSR4SNCbJcu;A7={Py8E3$<tf@NsgfhS0er$$T}Nu%J|kJsiQ0E=cy_P2sU%|tF9#^y9sIH+&
3Fd2|5MGT2(W4f@jj-29$R!U!OXqi3N@SvG^M`4-0+Sxp2>Q_DBQY>T3ilS3=HHmTrBtd%PPYhN2xBUaDGIu_U+UdRvle`k|7<o;`433KJU{
A-gC{)#|5EE<qJ4oTDz8X^Dad5F5m6L9-hXNOdk$2^X$aeKipMu8Z}euJno<AX#-bgJ>HI;TOv?8bA*BksI-T#XqK+pRp>Qwna*Cl;|4>DJ7
>P32k=B5-55Pn`w2~J4#k;ug!-`1&JF4nreqlQfeFn+{c~GE5Q(E`TZ@q?{@8V`CA(U*jE-&Ft8m}yZC&M252iBwx$f4U5z0@kAxcnqa4)oJ
l^-ba(%SyS_bz(sT5)kWI1NfwoDrV&cz<+{EUY8ynk?I+yJ-4gu1inYRJyzUz8gGJqb?+*E^qOx~E1oGlx@P1y%&zzF!}eEcY7#*%FPb9klQ
}Byp@?>6`487k*LY#)sYxtUen6l#0BEJr-I6Qnq`pf$69ss;ra+%fBJUn9UkxmQd<rOV||lE3b{FVY2OSAFou$Qc=_gpc+MQ43~R+7;omcDG
6qxKMc!5L}DWc6O0|}8ZT|ayKpFCE(H1b9#j1hE*4>p_#Z+!SWKoGAYi*6TdD8=iDXmPiGSdexCE%?T;J$(N#+_B7VEAl%_HzCUQoP_w9(z=
QzAcaIp|HmY8np@olbxl0+e;Et>Sm>Wcu;?pcm?T7VS{L8VW-v%#k6QhXP}y=P61s!|;SX7{0Fgbn-PC2K@AXvvow6#AAFA81FDg(g5qMIGd
H2jQAP^!DO)-ZlyktbVgUTLs@&N;pop9poAFROBw?^<-3AJ-P2P3uxF7h@K;ErN;grosA9>C8Uiw;a|~BLjhrhp6~`1^CY$fv^P2NA7}hBo0
e&5v&H=QOVf}ToKMX;S!_zBiXsDOmNZc9$167Z*&&O;UP(a5Px0-MWIBT@Hg}RaE_!<DO;s7BkY=7d|l{DN5W{t2$<6L)C*%dBv8Fw?0@so`
P*-M0PPHH?Fv2wz=iV7zVKQS3lx}~<0<^RnF(yBW=8)t}9H|K3@t}f$g88)I^`#xqGQE*+Ss0#IQgiain%||%#x?C9~@_YEeX+v;MYwhO95n
9J>8PR<bA_o$485sAmbVpTJOfrTb>FQ5H_Fh?Tc&Ki<i|iQ?+yzAh&D(pju6?#O^b?e3Cc#lfhF^Bm84F-A(`mj3IP7GHC*gTlmO}6Bj7Wk*
fyNmJt8=e|k2oGiuu}B-iK4pnteemEkd!Sl83iiA<;KI8nh7CM61|Q1s{;2J21Y<d=|dR<dTWA&$A|s{ZJlsvi-qikRs&{%5_~p#83I=5Isd
z$S-)8G6(AKE@>HVaF6-7m;p`a!l7PaIRX^`hK`ijGB>@^RUf}akRdbal837JRaKmo=l#gEwKS<(&;mmm(o0TMPUG*6NwO9}BZCH8`VB$$sO
ZR!oHbj#gbOM<J7<rLJec`^b?OYg(Pfda!r>CL~M2b7RZWvK)wzFw4nN9ktoL5CcYkDiX#o`rfBh(l+eO50_VSh#NtoA=5klb<apQYIYOH3*
lByOP!Qic%Y8BACoe>IjF3!gb+`)*8J7#LPL$;8c838?SkPxst{9w-&@LNbn&9~clm0eEcF6=n0BM(-UfnZy2O23)UYN1GT5)N!y2+@Q=5YH
=OqQz9%hYSmTREq7HI2R7L0UdJ~AbU;5q=5vioPeMi+`7G^@7zE80{@<PK&Wwp7FIh}oJ(V+A#8wTfe;5NXEQ&=VCDe8^<|In*+o8-=>=+8v
jLsMW9>t+^i~#JQ6Yk)ZB4O@LoTk^#lj5To0ca-e+@g%^wK*f8F4A$gvq1u4<?a!A7y$0O$sx!6xn-st05>L<AFn@RFqS~cHy8k(76KVy7D{
MO-!a?zTas^|8%tg$OV<}@lB2~NqOKbOt1{92t_20k0-749Ee;n&8Oy{DX59uF)xu0@WBO9lES%CYFCG^yoTr1LwDUn1BbXMqI^Wu`i}iq2G
0+zt6A~cqITIs;^Ch|X(UOC41~%|w9Kjb8&d9BoNs7|1S4rR})uf8&X*E9hiE9@P2lkMGgZ#h!LpV_kNlgWs_sb?gu@)BykR;6rmrg{+-xF?
PbyFio69ZapEdv(?p4Dplc;lwEtE{WYYa&mb$@Qn;T<jMEuSO?0TR-fF$)XLvs7>7{A*Y9h$rBd>X{LO9`pS0)x4q*6yjL8?>iR$VWuq4Xlk
k(xk_;eukOhRe`jwH6Egu}w5L6cd2iT}<^KS3`m;k0pcFHy^pt=(bzknA2tRGQ*s5msRqfRWq3IZ=9q=~v+e?=B>BsQ*3j&MRQtkXwb;+Z4!
r$iVD7#2wPrev8ZQj9k{q?XN{o*dVKXfCpM7B6Z$=aG}iWEAyhRlbDY)}=I7>}}T;9>ndEy@at7Zwxm+39&o7<tzo^<arho@STHjQa)J&C2o
n4-}S{*yveAepB4<~Yo};3w#;K<p#piUMzZy}4otKh76?|tp?~u2$E>1cX6m<(wU6>h1wiH&1!0YS8Qi*P8URu)O?pn}HDCXY)ZrEbcc5|~`
5$iBuW)06INK-D*ijebgBAii7Y9Cw5Mc_eaylJp+5#{2+E&7Y76ESHLEJJ<lwmJx0{DPRJA%O{Qo+;~0P9kNYhiCGiE4P2a&T0n8hD|TA($2
bmb55fp2CBS`|0$HgPP~$_T%w=Z53c!!{I&=N^Sm1S1}6uj)-*0m>L=tJ%Xf!g&h={kMo}hTc6sL(r_#v1QjPUFz2@bD!J>efdeS|Z}m<Fbx
^q#81RZwLKuTnSz7F13e~BJEch4U!4(hI^;Xd>$N0}D&uY!03;dsxIJa>X3JT$)8uC0(11s?EW@GMNv6Rf(SrrCb4k3-ZFTRUiT3$k_o^3!p
J{e^d1OwYaN@U8n*PGfUH=mmxuwoJUPZa`)ABHb-yp&&YM;8V4Y<n|cilS8&0hj1w5$%#^OP$;K^=J2P)zkLymK6a2I^8*m8$u)2b%zAO|1;
}w%X;k<0HC7)+HvZ7>3F(n&?T9svb%>)a};EOY*-u5Hs(SOcr<jclanRgK;{%a!A66rKPD8idnbif;c$uV+J5{LCmJg4Y!?0i@P=}vwm0l}z
;f$e6c|ti?RDi7h~k4{bn<jq+Jk1yxD*c+hCY`Px(Pb})p$l7z~{PB;|dfBR(d0^aP3Tk7}K#RG^1^&Tt;0K1;l%?tD^`k&p2gZ=X{8^lSF~
N6a$Ufmt^d(OMhb8*}hDFdw*}*QxpO(TDM9ZcOpOuQz!S)Ror(;tF9CQR}At}GuY<EHDQ%z*koOt)9DZt0MXy{Z@n-cj1t@(`0Bp$5cF926a
at|p+~5o&eK<wO&r7Z+SMrQG!sqrS}@qtFMohExZ=eT1u1t;Qxh*!*-A~p)ZD+0coR?qD1Ex4s1qEgo^{xOASC1=iCD;SNaSyHkrNS3G19HH
04W{Q_u~&2^ewUz850U>%nRvf9yF`qltLI<$;C?2MiT}>3w}UVc>zVek|xTdEhH*rB@+X_U;y*HNIE===wk1y5NNyP#1jHL@*or16YZe3{{I
yeZ|>vGc@qItMoak7Wif@nT0wp<R-bZx{SyGm&0*YP3p=Nfadw`hb{*u2M-q2Rr7mX&ane-3euOldoESGX5=KZj>UPGH4@suebG-=Jx^=Y@D
MTMwy@(RPpYQoO&*j2LYw8jhB>8<^B*;H+L;pPOrWhDNY!VI=Yek<~AzDhsG5E$qkEay25(q5%RsH;CoJ*);pfn+-uwus&1iK9-M+y|U!3Yq
vJ1zZnN*EFXx&rrH@hq-l0uSubGOqLd<PrgpvZA}-V~jNR=nQSVFTcIS5&-2A=Ey4g8-$?QcNK+6^W(@80D@-<QUEI`WZDb4U7Uoq1*s89=!
z1XFES{_Zyom1pJrOJ5h=4$#3{GJCbyjq#oQ*R%B2w(YeW7Jdpe8DGyGp)<2>mU5e*jAAEKr`wmrz{xSAFG7q1ZqN0dA(YCS=QuUUuM<0FM6
5d;S(-d%I(Gx^ro^6{3&rI`@|H;!$>$chhjMr&bbS<$zV5dk)^J*h&N*Y^Z(8F4u{MLiJ!sUBY;wc6+p!`kZw1}54C5L<<LNe4qAVf3{`Fh$
B4%n&g;({}#T+0(A^bt-mO#WxTdP{v)?LM0v~$mlGeFwmtC4f)4)XH@RMg4y7h*H+Ts5C>mTPw4`t#}tC2s5G3jkq`sipm6XlY+`VT3TGWDX
W|e70vno`S6nl~uQ@Ga$C<7W0SQyFEWX&m-dGWTn}?U^5CDhT;-Hi=xBj9D3SE*<n-4_&mtXrgyE_e%{sSTYcn>1HA+Ytxcch+(Fm<ySun!S
b*q!d-c1DvTffU+#3=asA61}s8%Ar(e%+{<`$PWZDTy^otUPqJvO>DU@EDr()?8;Wxs&GoPt(FK1aSs6b9-}l@gDGlYEJFy%@eXzYEnZ!6z^
4cfPq>~14mUZ_dsZYhvjmc%R858s8H9@EwXmRl8UYB^YA6m1q3)g$RUGwiRDUm=8V&_IHEeLA+3#+uF~Yb<4gyd_4=A8mW#s^}Gja|N0RiWG
(FF$nPdsq*p=u3oU#SLx5J!rra{L|z4K7`wshtPIm#<3u#dHl57k`ZKs-LqG9)ib<4F|D}kmo_k_G+suSZNId2U_2@5T>#XgwXJ>4FM^VgGB
08=9hapA|woN699|Ru31WIUloE3C^mKf7$)M-oa##v3=R_$iXz#(-e6kZ_zVQTcdAIp(cnlaWPuC;h-6cZzCW0<_?krvc-DL2j=3Vho1FCvB
R7ox;OD}a$#UEa37|UF@rUt@DitFO0&qj))2%^YxCiYE0FXWe{$cmkstgSZ9k)NGW`toL1)B;5MpfVI0PmIF@CpFKH<s_B8s8zf2^6K-wG~m
*F{udwHx?$54sr(%
"""
CA_B85 = """
CI2~OoM53ts@*pglg3RzzQgY?%?@6;-p@EK<dR&O_aF1a)nz3CFAZ$r&=C99w@9a;eAtpP1hF&4*exejGOH(GPZQ&&U*dmQBvi8#8Mf^~F4L
|C-vS)Tooe@M;8h<PoN_oqZ*S7so~?5sha~x#j`Yb1p4Cp`?qSAbLUN(Q2Cn5i6e+<+5C(*cdU?3O3sEF&JWId{pPx(Vzs3uW=~!BvF_+dN5
y{b70P7+LNg9Dk>*lT`M()OY8|2pOe#lG+jNOXr%A_&wkasRL%m1NrxF1dO<J4sEB<si<yUG8!ZOOnn;i#>^=I(!8A_OQO38wt}vbils;RJj
xAtdq&U4evh{^RhO$#o9?>?yExKh<uI&7hU^YmwJkbfM(@eXArNwHlMGgbbi%L|}t{v}u2xo_c9FICf;ZSPXpwK#XSK416mj-!4lW$g~xebs
`&xI2@o}>%JQ-gfqAxAID%8Cs21$x+_hRBss&@OtqyjS_Q12aZ~s4_Tn;_bfz>~@Es=Z?D?6BWYk{If+Pw$A)`O%br$=l_%bRupf#fo0E~-{
EGKa$&}9?F1*OWt3^61Cv^avzSG0YM8ww>e3<dWlNP>u7Ex(TB>(j|XztcBu`VV9z0>g-;)=n05x|M|#mZf*TLT~Z;^Zs<<J)*0xJ=A!O5`f
}9B<jfn^4&Kv5@u;2LoP3J;S?uh4P<(?4Sl*qIXSkH+P95bF(mv15>I>0pIuM3i{Pc;o^v7nETD4WI4umK1_Fvszv6{4=3yiaY>1To`2#<a=
dW<@X&`3t!HDzfbB=o8Gg|Z9wlncJY<<rp<~CObD&1W9PZ!WTAYcTwLxb#@0>BZYQ!p^Seu|1Zc=}3@B>39yZp4Kf&B;R)?Sr!)#_|XBVP(~
n>LN${HiIYwE48!ur6l^o<ADBRR~_Af`>FyQD={TRt2cG>Th%d}FYMBXPx$hysmCNZCbyziujg=x*OoW<xMA^$&<MQYnG*SJ4qrC!9p=zYYV
wvO#?h{iO<+uWEtmF^V8rJ|Qp#V&W^KzM+p#3A^9W-m@E%1*CHb(uut8-DDxA{6r$xy7Q-fR(rc=d00;W59PAui%)oLCQzr`i@zkqYeB5wpU
GKlYD#L@e|Wwsi!?Hw%IR%8#-83yp2ZQ5b@CjKOPs7NmIyvw%jUIag)1kJ7}Cz)G@lojhEyzNAstqR~qXWVEe|8Edw+8HoPw-G``=!yK&0mL
fM@3al_1=#7}-~;*<9R?YiKQJf%ejpK+*vkipR-8bdImviNWEJYbLBlHjKM#8Z%Jgz7PlCoYUMwaZCkb7)V$9>lz>F?MgJv1I{HdtT9se)|Z
KN?<(*@?zHBPjKL?`{Qy?QTsIIKfqG8XtA%9&KdDF^UOm@i^+@mCjhmSg^nyxQNHW+(h833LG;(%|@gWI~%@*b!w=@sl9EUOk-hQXpmS9$7q
a=OG;q-6sqroE2y+>TUL_{T#%|oL$^&7k8^&Irz9m4B>rlJKNjCj2*6`Hz)Si1#nB8bw}<n>15ktUBlaCE-W6>2lvO8usK%;ihkh7`W5N^{3
jRG7t9?${6%Pf3)c+TYK^%|g!_?Wi4EqbG~}5NdrigE9IWr;h$j-ADy|$ol89A{y~B|E7#CN)fRE*nf4`eEQ~d7nP4nVr7LE90q$l|qczis;
ME$a<wA09C5dUw9AXH=1c9rbc{a=aqLpjxrhqn8JfhP)<ll$T21eCdcvHba+t!m_Rv7`H_7_@v)k_=7R@U$&qMy?C^ODFi&4$A5_NS2MGr0I
mbL0bT5d2;SK6sZyeUMFME>MMSE`DyC_dnXTBzF{xx0G4eq*KcAua;kXZkVhG!vz;}jkY{TV<HiaLOvp?!lqdPo*v`?J0+J9<X$)bNWo`wi2
dQx+l@2dcFJi_<U*A0m5?<nzG$#|;n2+V!WIBncYPYrQhH=}`l|it_W7q*Wln{hnf=>|-H;Oc>2q*hyNVcGha8SDxtkoSJ5tRf`<LhGdP}P5
Vdh+-jOZ`AC{-`uBdnXJkWyj(2KGEnCR2+_<MYYhqXz^vsR2W|Vk??P4-+$@~XzarC<R=II0@GgO<P>}0sEw(iY?}sfge)Mg95?l%ooOjEN^
cA=hdhs%KPLu(v}ysgY7$gWPxqz_wad>c>}CO82#K=F|3E`Z#Y47^Eh-hCk|+A!cs{D{r@EsPU<vUEL7b<&V?_m@;FMOA4U%KYvtIfX2c}IR
zb6C8D6$jnA?RPMm6AS@bYy;amY)<KO*x3;iltTUHJ<KKgaPGOZ6^k$*c{O8C~eGZtS=C~WG^{u0o8e)rHJ#Yy5!T2!TLKU=pe|T@+S-Ktpz
c;M{N9sBp6Z}T+C048z<Y`>|nr=PV5bc+1B*zx#0kDPbUQ8R?+!J`zvHw_MGv^o1nsci?RWn)9ne*)?K>CSM{mfyC+`z94GxN^>gql*4tn)B
Kj}t4CBPV?3xfS6`ZX?f*xq91Gh$U0I`PU9VY^z)LI2W3nLqiZll7}N)aN?4`UZ8KqH`x>RXAeFt5Cb6f+VLfG7OO>*;WUep9fd5G`513tt_
8Bf(6m+1oSg=tt9*<kbF%-;FSQv?u;%EZ1X^`5D<cqCXPZPdjQ<%IJ6lBMvsf-?ux1OO{N{CJ(~VwI>EV4>a7__mef~aqiX`(dD0HA;!&6S%
z+F^cdk1dssTd<6Tdr2PXos%l-U+$0AdDlp;ydvybiDN55}&Z9yZ8#{cHit1813{?zJBz9$ER1L+b>x;q9RA!Oc9KbR7%Q1~OEM1|K7`66Y#
iH12n6#&GBvnL2YoCFhcT&3Q&I|=(NZD*iUZSzq0PZij=4ko1K<cgwaGR%HVqbC4{_#Y6KvYH<8fwC}Ev0QmomG1}U2Y>CGhqh2bGK&p8KOE
QU-zNvjPD;hCZ2LHhQ-AL2I!U-vGcGC#*3mbL;_C=n-n-t=kCJehfhYb?5V-YQ%y}e!qB2S0pKMoZu*K25c3I1yHqFP^QC5N??)lkbO(z1ms
51dLm&)*Wh9i(P`q*eqox+V&9+~ybaIP(Ch0Zk>G4SAE#wQBhlW~roeF@0=le~VbYBUg@#4mEYa3H&Z*s2ku6R$|FaCev38z&0F8CdH)m~=0
hge(NrS0As;v4MNQ2c>;%9hoAS%~)O%fbSU->L>ZU<&RAGJM2Xy5sYp28<VOB__?n#vp^LY+3y8}pEn^MP~yMetta|ci*hW}-XtuzV(~aD3d
4y40XRfrFw(Nu54IxZff9P<dzTvlCMWq})Hc5E=F|yKY87zAgPC?{D}*?#bIDLdw`eOFEY|eTVA;kQpC<xKfdl+BxP|qiK`HUrhN<;0);_W>
k<L@$31tlYi%1-C!&p|4eJ2KgA=Z{~^>0_24c_xkLv_08;GY+qgW-Gs4Z1_IFQO?+&^EeBXeS7`DqL%NIHf}N_*2hr=~_R#s<jL={iIO2WY^
bvg>Z2w0_3V+q$l~E1&!=Em?b4!Cdz5Xfy{VYE%(5*l`DV{6F|P-2j*h2gU!-xNGAtGwB*klTC5>xN#zo_LtbfvxRO~-Ck~~plq&!i=pT#fU
_6ERk0<xNF)3pLICYr1%wJHWYfXxe;Q**Bek9j?!)PWD_Qn?0oVZ+YC@1=;4TK!Jx_JkQx@FMzCg)rl;ApF_enT{xph;8H*a!%MwVt2aU?=)
3Lo_NvU*dMa+(o0O%t&`S#_*I^SqeV8tN^%^@LrO_5{O(>2`Boh;{&KO!`y12$qbD0)mtEw>h`s)tjj9<c9}APU`kc4zKn=4XD9zE6*@oPbO
EvQ!xU1M!Ftz;eqITZJ%inx_%HhS)69M#JW%+~V<!U8A0yv{Kjviqzu(B5^1=Mg9vU9veVSXPcaf;osCQ)K%p(Ye`zHgyl!p6?GV6n81&hDv
m0ftGz<`e{jqzVNs(gyS6rsmyf*hwvs3!!0y2^=?g05-#y$?s+gh=Oarz-grr!{o%e*b1DOF`(?;%uEXM<)YCO4@1Mxd2^bxc$1G)J<#7CWp
&zr4)R#m<6lf<2v%rux)$-wkHJhmb$1*EC8i$DFulr&7TKQPtwA9jMIZ0Ca&@xlF{YxasL^FsV4&xB8WSZtkVqWz~jaw<6+L;d<Qf9<gUJ>X
dKE14+)A=>_`2r4kreU>Egn@${I=P)Z>R0nTZ~(e`Zt{i22wrz=U_^PvXuO9zrCtNhkJhqU4{K;~EmAFKj=hvHx>#7<3t)L{>t7EWQ>yZCq{
&#no{k2qyuVAb7hxAM1$_4YkKU7e~5_@Z@_-@jC2t>g&%3Z&46z2E$Ari6`|OHgcs^r;3D8@~!x*tNiIjopShxY+zmPOS_npUNzDm{>`9s1}
FPw<9iAgfCne71RY6k;AiA%4ctTQzWn|Mwu+89T#PJz^=HjQtS9|{-4uRA`1#06whKplkNO}AQ+~Qa$t{Ct!u_%X@&o4#Nk`Vv6DRx)>1E3`
W5(>vyJrO7?;7=yN$G@$g_KZJOK2g^n*a0(qiP)k<0f2q5#at?Al2PL1oMWn3zKGuF-Ld1!6j9+lGFT2k}{*UZ@y7!ClmGdv-@{)YKL-3h}J
v3Hq^qK^Idhq%$vf;&-wA^D!YcQq7;bQCjv!+AU?0EXTt4A72!NUjTq|iS6=s;O0f)S%LzEQ<$6nPH&H|%Ckg_oc}G`D(Df)+yy=si^yX0!4
CgL+L*Kv_liPO$rRa`eCG79TC+^;qWEw}<^fpLoLNd^Su5Cep?u;lo#(%TXt`zX@D#&*_=rwt;CkLa2z<)3|^XtE5@wbrG1;_T}IK>+uIu8A
2sg=AuW-5BdS)y%QCmDTMDsgw}`$=R;nH%KgXKebPsKQG8S3q;;GtUs9?OeVQGrsh7CkgIdwgIL;YyJvNrUldmS+^aO^=A-Y5XHUxe30(mqS
_7r-Nu$_Cjr?g37@WJW7@qi^3*b^#P@y4lIBD~*>7?W%USQyYw&*SQWSWnC-44*sS7cdC?$STM>K<t@W>ZWeZl+S$&ueT-ftHPF3KrNIzDmy
C;d2RBEO;%fDKOC*VwNDvkV%zNOJR;yyRp?NLnx2hdjmcOOZVGB=Nes&n3c>ciR(q35p{cC3u0ofhEc#H0>i+q@9!KGbPLZ!y^0r%hRGcHYS
ql<EE6xrnyV9qJMlC2G+QQ9L)}h#I2LjBmq|dRD#06C@uX7>IhPC4*J!b5Ml?4tNTgESa4%p4}5!YLnZ%t93*YRz=^B|tfmkQdN-|7Ndwc~D
dFhrB3P)toEvlH7bC|d3y*RHf{SBEUDTj;U|m?XOMXOXjMC9lAc@0$E*c@_%}as%m?i_?2g(-3U@>=b_w`V;w)Y3vS-s-77>GM1!|79hu1y`
#xXo%1Cfa)2y{n6F=cT9GYkahn8%=$czFyD35&p-<^Zcj;41ykFk<|Vt2EJ+~aE-%t9Jf|Q`&kmCD{@jPYF>{)ekmc@(eh&P<!Y^OJLSqJ?a
|7CI~gHnfF&IqJhh2Utc8~8SDh5yENL(hW{&l*UFx-5oi7R}=2l#aPFhzp(2n9$S6+dQ<$|G9`~_8y#j>i<e80g-K{&rq8IQ;(=Is)<*^;92
GD7g9yg86-B1YNzvP%c3qyZ2jw>9?kK`w-%6g8J8>fgUSJf3XdHNBnN`oa{i4s&vr#=FdzCFI+@ZZ3j&7i!_KG{ZF~@^7S|TL>mrFF`yOb}?
32cXX+pqH`>+Z<Ao~T_QrtYDmQ$eLzen_r3$cA<lQh42I&$GtQAX0pXH(5!{?>#eZF@;73y)L2e!-&qDDh`MLJd9d%!Ov#g=9V2J=$4B+Ow3
#@HkDw-i~d$>g2u042@FnU=h`y@v6AuZA1LFcorTxAR1Nc>C=f>fyn^K8Dv{(E=N4VRp*s_UpH{9yiotAJW(!NB%n5dPtdi#trsgNOaGJyQ(
(aims7oB6!D(RAG>{XC2-T#rm|VfMZu7J};e-!0WsSkIf%i%a9L+<l@uVX`@%$L)|O{a1|n^C#C5rX=M$wO{;}8JC1_1Vcw>OF4CbHY$=uF#
6HGi>`bp{qufgv`&lL1ZgvVnxKZe6DFCFMNz(n#mb!<T88Z=eVrfwr)L%?{vYWGBVzB-Z??ySnxgb1NXdNP_8*LRsG7rTM7oJ-rvm5AnBqhy
{&mz;7|!Z<ZEB&NaiR$Yi6|PE?0@^pyFFRY8vSPuQ}QU?IWAi#{^I|MnzY<a%1iUV6_mD*`BZN0L28Mr_Ab9YQu3%S^kE*$?q&Wb{@jL6Y+D
8vNdy7mCX~Tk7dT=qd&+Tqly!H%1Pa(p88zq}{N(y4{;%KpmikU-<Q7EBw@52Dj;Sky;>;5ODGOYWj4u_D+Wx1uFk&kw{!WgtP9B>3g-=vk<
@9;&sQ}HyM*bHzzls^MT#{oahtuKiMgAEl{lzE=nA!8LeJv%NWwS{ZHsVzr1CDm%z&~HM+D6e%Wfu_#H7=?r{jC2-+WB);Fo`O-#^;fRugTz
Oz_TG7GzdX+S_PrO;^_^dP^?BL{O5~b(3-~*o5OJ0Ohj4#vOm~oQxz$RbPlY4QiD>|6rQ=uouXVP{F0X8{1<HQi2de2?l5xeVDhmHktk7D0{
Yn=&RcoueT(X1$j)IW`_b;2|3Yuo^L`UNO5}#EiGGvKx7(tVj$;N<mj+-`9O#idgc$%Q`>i}e@15f9z=f6VQ9j>jG?O8&UAo+l;CCR+0kv3s
(9<ww4XH9G`=aXh<5Rq1iG?Sz7k<=Q)BLN&z=(bMm2^KvAs;|Wv+a>?*`j49`Y$>pWUi#ELYS^hwB<l&D94x?KZ<!Td<PHi;R(%!ne9?SU7W
Qi`IVa_kFQ`l@$IN7M5Y=8OoSOG5VLK|WnYa#d6BbDasBjkqYFPL_xqtfTQ+ov`M!yQI6A*Ge}dP0&1;TS6?lQK**xNIL=02cH0OpV^^;n*L
@4gwR*}i1vv%q70ymJ>15^1~OjkJBgCaUGt|g>Vq}=Hz^fcn^j=}}@@u-d1lg(=Y?WN$knzSXjFd@9j2qv5|NrPrY7^==E_h;*gJ=UMc!{5i
|Vlos&D9(SUMZ~WVaMP?@TYfA1{!DRrq9lDM2e#5zSI`Bo9DEb@GP>1g6C-^rBj>};#i%BzvuuH9b?g(9yfDir3>c9Apm?xVhKR>%i#&ce0}
zS*e|?g=nA{R-Vs2$aou`>G=Nuy^0X);!uszTGcdJCDnk%)o-uhvj@#N9?y)Z6^pM4s*+`$lLPYGlv0gIlJj4YP>-HNoK901~*|J%3fRRCYs
G(CsDMow#$vJ=gvTJtm~{~dK1Rx|OxSK~8WH4IwBtfvbRo58lN4Aj=vAfv(_C<4R)Uq3k~&aNFM+y%X61gF8O_0`Yc?p3Y={&W^C&+90din7
l^h_&)H)tkU5{(i4NIC#+movdd_>O_8(As!N}wq=1{kB)zzs4pP)6T~hGS=k5gCpE?&!$VkNmazT%LlfN;U;f(9jR?SO5$Q5uuU4ymELKDI#
Vy`fC;P5=wez*rC6@)P)lrGaF1cV}mJw|rfH%$DN$MSD!Z=Yj<#2O2CPXLTSC$gEU#(|NpktheIY6L;%i$i^D61a<@LN@SAjTl((<wJ5{9z3
A2YN@{m^3z6PLo&<0(Vp_4B6trj_1RU?8RzMe6}%O9j+xUMLaEb#tEjD)jc#VVxZE^Yv%H|L^qJTJv>0+kcRp&s_UI$CH>$=|G!+OJt#U<AK
1LH(1t{&x(j^RxZHzYD$XxL5-Ny<E(#<WXd+~wKB%Ol2(D`3$4k)U_Jliraj7K`Ls&d5*_>{?N{am?{>5i-y*Wu*B0L;{LN+^bggE(v1e{Bq
NvY>JtLV~jt=wUOBN0f9qFp|Qv3OI4vV#J_gL=86s1p=L?zU5nWA*_nU3;<wBmS`Hto=kv>IoK8aX|;-qD5!D#+8O@vEp_4V_}%WeK|ubA{N
ZL3E+i|j~+-hfrHtUh9$ZsT!l4eb<RPVYoSp!8qZQ9{-XZM4$<?^rk<nW1Wu;jF|7{&0v;9kPgRfD^3W&1&}1PCqUja6khOr@856F!`_tn@2
B7f+GCB?|pD$BB5B&{_AQ<@gXE_A_Z8IM$2>mu)-sqOZpurC!;R0D1j-upZP$B<H#nDP0`r(z)E-%bs+1c(|x!+xRixqL`T?nz4_8%x9;EzX
=R~(FXR025VoI8>5sl8+@GpD_+Xv(WjvxE(KAmxw%80YwIa8d(FAyX@xs0YalBOZfxX1K@C{JOec1R(V@H#f0w+z^v`cBK#169yP;bPjs{qY
{@$z8-pziNhfJsF}233zi$ICpmH&bb?UdAp1Atx(QAQKFFyg?g`Bx{hc1R!7OfY4YD+}E_ZlLFI`YDGTBP9qm7<as+jJ9ApZ8^^x)<S9#2Ge
Bf+u6Nn;Qk2oMG3|Btdxq)U;GS|60&McxH%#TCFpP=*UNK|k@FtTT&U)1rG^Yn_XU93RmmLh>lnmbFehdzF?dQysg|2ARj3KfWL?AYV}Jq95
ydPmiQy!dhhrRC^`NFKxXu2b)Hx<KIPCK{#j&mLK<7mmVS4)<oFmW|)zT7b|xjOb;UwIt|KJco(MyLm&Kleo$Oh2l|x*le8@?b(==6d+vfJ4
ymG$)i2Jt;UE5@-qSwKE9>se{nxdiQ{{{BoXnaq^B;e_tLNu-{vLp<*ChTae1W#(=6(BE)V6;@qjYTRY@{Y6yPF~t9@RL~Am&14-h5=|{3l`
PvSO<q%#?tB(O=f@+gwy0^C}#d;Z2cI3I4KDu326d(}XlY{UB`P%$w`10dOAt!!(%vzgs8f_c8*r0xjgI+QI)lCMeu4U1|7ZEFS-5rFikFV<
I!;W%uCeQw=|rv+jvN(P($tM|Wj59q#6@puN_Oa+^R$R)=u{6rwN8EhYGOiScGV1ri<lU0OLla#&p*G#{b~zLg5HE5_Ib+;0t~JX22#9rlH5
OU?LNTO37LI6uEE)~3B^0DkU?i48M_-en#2z`HmP`d5e3?z++KzdOMwj_2hisPMcrYB9Pr9rwTa3W@k|ATaZ*4?D~*kmtLhtcoOggXNIGZVe
s!fUpi#<Zn)ok<##<>BD-&xp+z=h4S~I;hcF69sJPL7*ZD_wu41~+<xl?DgSz>=s^P--GHo;8+jf6UZ<(E7?^|O`wrVX;Xg$D`#bE=n*I+nR
!40U9sff?exfUV7Myap?XwyIKKOuiW@Q3OUxFyZDo`A?)4&W#;+T^Y;i4>>=6d?UrOpN+PT5X$X15F+=be(l9ZU}+@O};BL`45x{4sy)+_f6
?E3q169Qmoys5@j-r=j<(T$N(-j^`#vt@^@O-z(saY#jcPLX^mGP82z3NV2F?)YWve^QG#M0)xm8``H}-MiTvV`&#<@ZU(SqY<$y^{mX#9GH
f51{fEUI|1B3&Bg(Qvs6WjyJEH$2bijiIS-Apune>V>9RDUgl#5*%tiM<^=fptS20r~C!bo|QJl-{ZejNWs;R?n9*y0l<rbr*|)4?XRYe{iq
*k=xtK?)rIc|RytzP`8FaEwDU67~F2#@Sj&wBz&{D@M~Bsp!&;Bs(%(fqDyuV?|dp_L_EsT26G~cutKQ&o2<eVdvO(9onc_6iZwe7tz@0DvU
W2<>gWv=X}ryy%Wl+SqYYIuzUdDSEG-fwKtCG0`Y$v^-?{Ji5>R?CBx^?CazM^V}#@*WAyiJX>Rlz{30#L{PIgQMLL5X(k0%5zTDsYkd*l}1
!2z{{`cB7gU`#-CF688V-*XUY!xuvIN$L$q79B3-s}~Lt`m6Z@A5{r4*N7Xjv-C$htbM_NA?;AdIMCh)~q-4inac^{f?q|9uab)j_;NgCmI4
lXYOxUI)uN)s;EEWbr>rFs`Nq8@SYdr8v1W94uZP8O*sIRgB91omUdXiSY2l}sY(+X_oWGE;~uZE`VrX9lkGBM(g?Eab)DJ%V{IDwPI<pS(6
}R=Vw*cvM^R!HG$;#}+1OsrhZ_7{9y|2;uJ`^h@voollFn)d*+JP5NmO?K8vgPcp)95!(8-fUZ^&=a?Q|w74Xf5TKmK$XPl7TG%4#AT?n{3$
&0ReeW9Fw9gH3PzNE!g6)P9qaoZ#&8nKRbCvAN*=dHo*Il5~^W8Csa|dJeP6MoU^OismZkW~(<haOntmX<ixbr#@@bZhyyB-Fsh+0?&2UmGh
Ij3$tX}8K(p58jiHsA_(xQ{14b5=~6pxG?i3B`Ar#y8f(O}_-CeHhDB3c)TU^7&?WZqQEFKh8H1In!;e5O2iSMmMxN2Yb9`?&V%2a~dZQVX`
vwqslP_OMFu2${`f>DQIUh%v@04Ru8Lp~AJY<L|FN@K5IlRpLBHlWw3<c)Ux}6!wi!Qg%v_;aKBERTkq;#+cC0L=q>EZ}R8Qt-f-yX=l=!eL
htP{-Uw(2HJIjDP>2KpK8UNp(@C9h<nNeNx4QmCM7#(!;O(c(E<8TSs!y71k$runX7ri-O6z7G3Pf)TF^zK0q7ZQVAOX{_7Gg&*5SNCyXBA>
0ta6fLR58UEv+cdH(kA}p4mDtvYVgjvlDVy;;vr}`MK2MCE33gL0vpdN{Y3<I+K<P<L2en;FG)>6A(LvK*7DpC$4-c?jJaS87gvp1kM7}1se
O^bdSzzWW4PD|JTq8Xtq*pQ-A=NQIJw6#qt&T|UG0>8A^(;BTlrw)`4QMeezn?HxopZpQv*rKMg<c~3ALpJgIUad(O&d3^XvIqxryE-qep!k
bpIHkRb3cuIM7~Pe8(c3PDtS8b&_-z`cr%tNx+B}oeIvDJO!HQ7-76Y&ky^~KuG?hfYupi}qR{<FKrt4Lchv;j8#ch9j>vAZ-Stkf1$UTo2F
s8jBu;+;>1~$iawL-fzBF^RKFHNNw17#=z)kn?-T0UC$SY4H7DVd92VvHEH7z8|EKCs^0rag?m@D7>fN(%{HT#FkNEf@pjHa@ZF*SgV1k<G>
Au$%wTt1NEKCO;Sg|6iy99j@C)g~_NIB7n|#>DsdB&OtU90tar{XvzBBc>`Fi#^F9T!~bz1_U+d77y&jkG;cIdLdE+CmI-A-fxu+A$6oU1$Q
S^j(cGts3+Kr3gv4nU=DeRpEXoFGs^}L+!3!A`Y^#89cq){SL6BU+saJtk?5P(Qx~_U&_h)tbSG0mB9BLJbkQsL+>;@MEz^X?%g<vT`ExRpn
HoEBsO<8MD;!qZI_QjE_*7Dk4Q0Yl&O_f!B>n;ZH!xsTF`vQ`?FU!{8r_$XsJH@pLOGq4|*B1huJMN+_mrz?yhKsmx{+*`r-Dc#%$QJ{Sr^#
yYg~qaNgwt&I2)P(o<i-_iix&f*)lF+#^xCUNpri*Dm*qSO1hyO|tQP|x<+=lk-%onsVPlj?x;LsoNe+Ze%NGJykAvxg-u5W?0KFXsVXa>bm
e=VgffoUpDsahQq1fl4m?OGm0KMU>&W1sguNMIQ?~4oQ$k0pj7=ee{#gt$NUTakoQx^b~04s58n3DZotFO=q8mZ!jjyY4ctQKK;!3C!AHfTP
jy0WXF>Fkm#*SFfl7D<z~pJLj)WwKx`b26PRUSz7?J<}c*JE1I|`AGUU5N-+&A=wc?knv3*y@(bv39<gzbvtLvV(!s`xQdn`63HhV{T3+4wO
Vos*x`PEwCU$SfxV_*-a>u(79RSt`JH#x^VHNxQ1fP!2*`xHJ)5f*6(Hv3tHI&6=6VBA<Pf&&;mBI5XqXlZ0K-+nAfRiUB@)<epRE-1Zr$#m
85RVp`FVNJh1!$mzFMAoIgu%!UJY7#6-}H-pAYhZ_d2aY4b|K$VEo#ik(w6%1371*Uq7*3>Q11Rco)$Mv?fQ~$`<_UjQ}TR=?(pfeRwaO*@{
{VM2>Q`7W~PHQ|{kM5P&(7t<XKh>rqMGP-aFJ{V4$S`cZ=YBh#>Gr|G^VUsJ-DHw_m3%9^2WZz^<R?;~fHjIkR?+t(PP2^RitPyEThxhmdRo
IO)i=rUg^)jjK77XJf*u<Q-YL2CUbz+_<p@m1^Mh1@e1|8@uGo|{D2WQh<o5&~DnS>UymDlrwd8;^r&X@@&uj{H{72!`F4%bHQu71^w)8ZB=
pT^oMDj}+gVJ*jXIpivd>hKuo69lZ_!aW|$_p0-lRW*Ckw75LG2_JfY-wAwk-3b`!tE3E_h|4tSCvF}oP>sZgbRDJL_vSGGQDy=K86qzvj6P
xnmFzfkaDLqKd7O1RRI22}i@r~nsS<EZYVE5~a{<dEJi$oOwqqR*<UMOB#)yQO}*oSG0+G{m36#%wI#_%zNTjp2L29%y4N#rS5YC{zO!26J^
SgH>#xMEl)eVhBeH-c1u6#%lO>J&rUJ;3g@&esi9yUhRV9UBz@mF1^e_M&8iweWh5-3)CZ_3{R86l;AyU18cP2ueVfDwI4LCA(_-cN9MLT;&
&Cy2u{Bc4#IdvYG6Ja4!@UVVM)NZ1a?O;l88j(Wk;VWi=)g_z&XYB$4_H$6idGlaDi=xb&aG6zQ7%+tvB=z|1VC+f?M{aOHU_M-=2?T!_6!-
4-*tg!f%nTv7r`6Gs%~cK<1PkrNURel1|t)Eis0dFU<_>OVJHMj-ESW@$gvb55M()I@@t6!3y=<-^<R(kN7kLu6lvuEk)uw-ok=f9bcee5I{
x@;Zp*v+8ye->($=a$%@NZ40D_#ar`!IpXZM4)0|Y{<(Y*`tx$sOcml79LczX`O<rC6G`_Ro>LbbrcuQVF|aGgiL#$06ad-!cBjnl!@=f9Zl
KqQ(>Vx+TND8456u<uxw(el3TD@9tWmf%gANn`uoSzTJIx6iRg4IyIu&bZ!4De~W$B;`qqE@O{n_$#xG>%4C?duaBMhTwgJitx0!?d-OVL7W
og17J_{XvrS=>*B*tX8w;NV%dA5*Op=bA3mwnoT5Mab_9Nrs)xkD)vh<cK_9YQZaa3`5?lN8i%~wRWNt=%-QQ>umiL#R*i?KxF7E6zLfg@6K
!K)}W&Gf7Ynr*aQ3|ZX(nZ_Ti5U^KsTlnyT@`FtrbW5JAlo{Bc2rTzUxN185xa;CKBFQo5`X)x$~LY<P1kBiQ)1&d^~_Y2p(BI|YUEt0mfj-
kOR)p8gIvtH%=oiDC4#(mjV>x6A{}>IbSY3o{b|T*ey!Vb;D5L?bXhm#y5JyvY*)`GP5XXYs$t>M}Nn`1!d#Q6>`rm^d4~T?Z2;ovN_La4Bb
sd*u>JdTsC%7b=;cYi%NI{QDZx;u0EfZ6WarAc)RgxR;dN1av7#5(P%C0)vY8D=v7eXo<Z=8iZgH{e*LPH}q>CJpD5hxJj7>d4Cf7?2m0Ed2
=4&u_ErAwKW<{lM?*>fu{J#c<mN=FL?V&(icA168?*XQJkbl)BhMNvLD-YhBU4bto*i@&zUkLy=3>O>^>%cvk@r!D1p0uMxsMCar3!01FJw0
NdqrX`WXF)(TiHTk8d(tz!5=zfEBy_7XD-<gGVy7Q60b$EWp$Jqbv<il&g1r8YJTY?hzSn%x5x?kf@MjPHRlHc^VZF3?#c_<5GqE?}G$q;~A
JU5D^90juzoCH``4)_3T&;{KMW60|oby#7)6pg?55~ybwI-XAuE>qT@5Jy(Kv`zWKB(woUR80Im@tHxX!&BI4OW=qYHl9uP4A-rdJs!%kQ-D
F;!lI`9zsfqWkk9@(?at8O>^@#Az5?H}`qV}Co|s>X41fGgcg5b(T8Ln~ee@p5#&#&uIw;}H9n0{7l0?xBoRN#9R~2SgA9YgnB`1R+jTXDc@
iYB0AD1=Ou1)_Sj2oteF~>3c^U5Cr(JQvUR5Cjh$GJb_au+7JTvNnQ|U?dZ#6SqH^M7bOq@5#+g!jA5)G6MR3u7u|sm2;gDT0nc6Nv2tWay4
O_?!=Af#5c#|kAP4{Z-cGa+(1xxQ#-od`IoodRdp}AK?$%+23uZ(*=RfFD6{!*r0r8Njw%((hA6#oef3Qmr1_xlK>#u`bqP;v+t;n|z1QU{J
RA*={7oYpV+SF4I0h(uDxhmbBkX?tDoV~~nO7lb)jo8JpQU0I4V9X8!O<*&gbbDsBxZKtL-wp<_T7RS%6Lf1pLcNID4g=d3@b(}ta73&Y^2Z
wv{N0?C^iTkx5We6A{x=T#&R!G>Ex!0*HFn<EgAV;$@y>ijKs&cm^k(F>4dHdbD@uM*CO-@StV0cYQ!pSee}|pZiXMpy4Kf*}Rg!`(Fke+zE
5HngDzMrE`M5YZYf(oH`EH<^N!dBZt3Px|1r7X{q5W&z1C$v&sTRcz{+3Vd*IJL~_iH0m*$k7EZ=l<Y$XMylK>iHb(dzE0s`49v1Le33{W8L
5^JkeW8W-ng4Ed+iQr@u?7yWxtO$-6%v%Dv317K@#sZJ*cEasy>cs_Gs`do)PQ?n(W$o(Q;T`L+&dB+4|z#E~Wq4*!ijnXFvNLi@FbXKIBJ}
~@GlpmmPBysw^d%f}3+KPB1=#`Z%wEjtSK-4D(3?%t);JF5EK+6E)s;ugJGkyQl)s+@+6Q`#8-4T9#?+zy9I(sHVF!en9dLF$QH2f_cDSu(d
o)y%;<t=3jawcZ6sE(4obe_KY+9#}kP=NW^y+N~}c-j@of%D|0@p?wY>o;hFE;TWp6&A;;BE&lKKq&oo3kT0hy|JQcYvZ@oQfvc_)9<|c4S<
clv*;RVh5{a5ExC*yCB`WDH2F|c^1wmMnM}s)`}E5=Mx2e%)0PiV<~>+Zka~6K7sMA8A1(1H17kU-BAPMmRr+EXQz~f0;fmX?rC+Bm87{LL3
`KH>$px!5pfk#5DE~PCG8CrHQt7a;O13#4oGc&v9m+Fy@%zN`+Rc(rbcF9|%>qH=$0s2k`rSOSX$QlQC6c!k=i8d)6{6|y<Dgof1FIF~WXU7
jwy#w5E+_kVH;W#)KFm`nr2(*M0Zko`UK(!YAfNar8!G~O6E*zqRIdr}GA96w!9gR#68u8P*9%4$hD4AS?8pTe!iv)lRK2uvm3eLbE<;(}$t
Li2MK#0idFre&Xvt1X>b>G;)5LM?sB>AFz9=g#u*=+4_@}`(CIP6F<B9IoeW^)qBU$sCk0`+g?DQ9e0Pg3${?QLWQGTkcM{MsU(zM@%zMcw6
V}z~`HlO%It{EbFPfP2r6K>SA@)7leITf%|G9?8yc9Jc%Brnae!VKInE1{gw%r)0^zQ<tyX-kROe=d1n7h%pN|3g_R4v|@QP$y89!)rVqeN%
3-+A%UndKvTAaYmANH4qLpC?p%YoKtZw>kAr~CLX64#;lo!K~d$5YQrbqP#{hYlDcojpkyTcAGKk+PEgTyB0td;AZhF;*pk{i%eN1ClUweP(
M4@j|LfQ!0Ef-cz=J@&bmbB8`P9@1xj!?8A1dz(_(<b_W$nK$BHYZ_Bkh^vjYOfNf|T6xC87M6_g}598ng_g^L<yZS9<}4-RrdYBLaO}t>Ic
W6<TukT}WP`s%OOi(8zK)TOGKEeOmB|(x>PzBB`nFx7fMGKU_m{S?3mL2~hZ6@tm5^9zYeJ*+v+{ZL;km3(O3FFBMg!9|#L35kj5<5S#hXNS
0p-gIORwW@>UbTXG`)UGj)k@4ZUR`|ol`TMGKN4L~ZAjCv1ROBQnhiGDWn3L!fCC{a&+e`66w5OWzVs3>GswmV!*fTjH!fbRZR%5K#m_jsW0
`Iwi=cjR+34KM>TDGWv<O*R+Ca2Wy@SZP>v${_(q8?nMOezSq-6xu!G#<PMpuKU&vSXfZ7j@}4*XyUdY%u@*^k3O1oR~tKdvP6tpEL}pIZ_X
HJW?!Uj&9zqYAPC?qOi0rS@iAKW4<xgPo?MXDj8Oo+!vBEnNv*sl1t9)36#S%0SyDFdw%d!*7o6H51WJrEh2+oCV`3##o_-&55o0_n?754Q=
<6sTi^fji=|x^8&80+>@28L-I>aC3%OEUlI5{{5k$Zf0+aF1Y6u(vaF-;*{L?kvzfB7E<QneyACkN%mu7|&DYw8XPnZ||=J6VZ8i8+~j5*#1
?hXE$#vRe&7zeo-Tb+JUJ&HMg3q0X$2$la*3_r@Mq1ENCqD%Y2u11U`;`r@m|(r2~?Ejxx1bsg;r>mKVmM6rzZYDs(+oYZUO2~;YOGMLVyRO
G^_$!Yw89t5+RkveYiH^?E`xC5dwtfn?!mc*6~QXE6;3PXY({=%2c76+CiZyhG_gG%q(NbAlWqQEwZuEg0~f)X7)`;9lh@WzYAS6m%#<bUqJ
XO0)SgLL>BB?f$+9q3lFWNR6mUTle~f3SHR0s)uJ>RHwlc=q*!_gftS*XPluPAhm6GYNOy1s3m}Z!buHiliL-2Q~Nr9sNNqF9<+h-Wc$42)<
sg^<sGgBCx0VZb7oXl`|Zr381p<&u=a8%hCzq;L=w<Tz=eGL2I$HwYW|kgbBu)cAib!mN<k<emD^;3mkvw%`(DaU9$?h9N}%tn2lTqV7-|$=
M3FbnICJQ)=)cj>;ELLy&U4-ueeH8_-d}O`c7Qff(+6jw9!5v2E6ih!$=(UdI6?7Pc>RwiMpLnK<VlXeO>I(2VH^@w0$fb_{1g&jv0jhcSwQ
O$kD)k!0J4%$dkZ@m}Y0|9Q@p-#d?5mXHa-)G`S*B@d#Jd6|{u>ka3@DjU4_auJEWH?oq@n!dLiPwH#A4zt<54Rgu(~2mT!YA{nk20bvpPhW
I^qgrNk|F+8rLCF8r?DsO`uhb%#il%R!n#vb|aFRAd)GBjl1<Y5P8yWq4N#skJFiSB}%!G58gsD7=3>;U7O-?a;&nTmxQ;o=I%inonI>FJ`^
30eY%7FSqfcX&rKfsxc3@uFrv*onzR_M4hN=87{yBNaWDG1WxTXOn*$_{Z~3t_?%*#@;Yw=v;LTyk$%{TP5Q*s=47C{LeV{UVJg}&3M$}#5j
gk)rc3_*&DC2!LPp?{&xpuQHrsvMZXZFM2xkkTgYneB@>@zWZ_&J|23mlL9cC>rwD^#?1Z7-Sl;jz+QI;}gU`Jhnm;W>TYbz3V!qeRhaK&y`
*WI5@&_R;l6M-+^nRG<PcO@b2>JLnn<nN3fq%omavS3q1sdjV7AnnkuAu|LR4GJKl?r{2<){&(VEVSS8uMgu>fXGxR$^4_H1crfba|EeZTK?
k5Rlv&`NJJ`lhRQyq+>oe#(jZ3Dj|FWY_+w%GF=+{{T}~`E#l!E?#?bj+Z>Oe=xaXym@4DE#v1;KJ-<`q^7L5&^dsNq{pP0wHglzGn4kV28v
jsOYBX_V36a8_gKri-I;@1?%9{@ScjRRmtOoVN{GRx{gHY**v67^NDg}CPo6m)Jry1Ks6|>8Kf%bHyxJ_GoL0bK@^O`&C=jpK-@7Hu85`6Rq
Dco4fnw12F^TUDJY90Kvg&Ft#^KK)(eO|U+<4^{P#^ZfY)mPA|^3E+8{4trZo1b+|v;ZE*9mV^@VtyRc&j}NWD;fSIsH=5ZYf1RJI?HBSjot
G}Vi5-BkOe3i{~v++h9Py*=p}f49dp{P7{oC7csj*;78sPjE>mFqVfpiXW~xB?gNG`!S-T9&qKz2N1DWv>HtDn)KS0#Wjwn0>eaWQva;vBq=
(oJR8N5K|;fjXv(AN@<PnczQ?$xtl81-N}HusWZMcSK@472Z(ShT39C)VN3-WdBd$xX6)M`Z-@_Rwo2tSD3Jc9)Ei<OCS~;d7_}QWmfY_$2R
Hy6(HHz<A^wEzxZl{~tk@zeShLQg~;*?~Bx!mQ^t2QI+Yd7oX!9rYFN1hBmD7t-vt4YGnQ-mW=(D7tv-{miez$-L#9Nf6ClG_K!GvtUiAc7w
c|x%T!<aV76+m`1ZU!){|k_7>n%z7xqk!(g@*?WzjWo!<WHqMJn(?z-ILl7yHA9MvddHl6&}EJTseg8pQQ-HuXLN7yb<Yw7>s68FYmm=F2SB
61Mr{pua7+7yl}dUpOlR=eYwlDUx~P%y278U~_Wy7NE2PidNj~3NK_uYH<%EM2E~ISZ;9^*ofXdX7%11asdFzcWeg*O;oZ^NwF619zFD1x(X
}J2nx~9P0CB#TI8;0=@$93rCm_&H%rs9{obRi-H%~SJQav37X36k7r^~f4pyZAHo#ZWpRwNR@lPlg{@4Q-l}n&HcDvtHy~g5lmRpkEV4@cPc
0vcZ$-<SbSz3K}zuPxa^mHm9!WGI9)<d?%Xo?%~xRCvgz3i7rKY&6N=Cv+CR=D$3_XmA0qN3Ra-|$<^=N0yy=+A5{V2a)DH?Z2Il*Mel_J_a
~`<*Q|xp#~bQ?T=g8T;2r>><cTdKLbBe>1H}zL-cGQ#$or%(3K!=Eq<a|4Iy*eI@7AJF0Ll9xqV=2rT!8TNKRg1aje_mOcuctVhFToP$)?hk
6v_f<>(mj@TLWLt?q2I31Z%%Krou`12=ABHGsACN@}gir-GlvZ|TO6#Bb%{4?(Cycg519xnL%*9Y)xJ{12IMxz<0y<o3uSW(BZ+&HoI?<y4k
6b+id<)Urn^V1@G&93Qtospaq=6){?-o9H$;(NhK)8a(ml{c~z*vTwT(H6d~&<oE^cw9$^<M+Q4{_;EISGa9#fm1yU-vV3dk0pu|`7t)$)BR
tZRdngy(d?e&WZBmf0Wz4E!a~6w2?A6P0Tu}oMoX6y{&dE12tiRM?CkZCYUx2#35%@~YCoUuE~@^jy&ta8--Jk!0&WtoFO+B-31SFs+m)NUl
0?F!MiLnLuk()l^#CSk;$?p8q0?xD67ddQoNDO**IBNk`Y44Zeow9v1s^tSucd?Mkvi3`cx`YtYJw8|F4TD7omdFl7cc9iFgVKv#S#HP;B`J
ac`grqjAe5>U{8X`68}m5#!C48E9Yy2;}=zh6rK4IQeK%Fqf%5e!CKWL5bI*?L=oA1%&U0##S)Kk2qGL$RKW@n5DcDEm=w6-4fJHFh}W`5@)
7wg389e(fl49?)_(JGkj0%50>Xj+nvd*rFotVl@X^slfD!)8e*~3eP%;Y|N0x*gDN`{K0FY;2-`==gbfvNWNjsk#XArt-(SNqTAS~P?dlpVM
o6-;-Nz8h$<7c)n$+`hB+^~NT^NL-{a~LQU=A|^B!X+e}5Cq<a9IC-q;gHuOMzzw79uWQ`$358>I0$e><3GJ_AFvPrxm9{P!H92)aQf(Yh=t
e>u>*&ya&vh3DxB9tD9-8+BGZWMT#WT8N_U>~W2;{e@+0ViAo=09LYxivi2qj)1tU!rZ#&xS_)*Dw@hM3U{xLm!&r#PZ_OvLft<2L80G}zvb
L>}$78~0zF8MJI#jtH3+j9N6x><>G?=KD)p-8$~ZpIX3XRcepNDlXQ?rxpm1HD-lhS$@F4g%DZw#~s9CE7oetg_e+{~lU<7IL12A9%j4sAUa
B7JO9u8Y)T)`r5Lt4e58pMZe|4``1}3!U_!sjgnoJeDXS*H2&fE4gJJBNsP2@`(>o-xOEKxno8;-R8c~S6Kta>4A=V6l0?p-KtjcyuM7&~XU
iDELFb1`(JT!86ru&C-UI;`R^68j0Id$B+kQ+St|dTq3){Qs4g<@J@eNDz3kQhDFTr<vH7;UW3;uKucayHvUOgs)3PNXlr+%DH@<_f4_EsAn
br;({&?^c7Zs*V)m?~6vBnj9AUE{z#0QgJ^15zQ50~yB)5eUoI=B9p3KCK7=cK4;Gp5_=Q8{qxtfDe!<^Se3RsGyJ{ab<YQdI~K14?PSra9N
7g4@lI}WuzV_1Y|>c;<X5QRY*6$!4clR#{Q$F+>LADaV*tb#<I-0Ya!_dL=%T6<)9D)@aUMg=_|e7GekcZfRQfa`BXfVU@R@=5v#a&83KV3M
b(ri)%{b_4ohj04@062x(cBS?Us5b5DcV*PNU;rmcI#Sv}Ls&^!lPF*Uv^~NH4oM2upNob1ESs5~&9hrAJ+?zuV4A>|YsyhlJ3uauu;B(=+t
BaZD+HcoU;3i(GFzGmM-74sTARWAqNv@Te3OFJ@6=?R(EBEiMycPvp&m)(#ZsJZALRL;G<L5)2DSrNSUbOU?tk#+!FQO_)k2(UF@&b?y`bIv
FzKLlh8X2fFvGpnSG;O>JR`4XoswoSkkzILRm{7c2`=)K`$Y0G<rI^^@YWpVF%p#O4~EMKB8pD+S^GTNQrGc0foc=u5veT=_JsCS2@G3~&w5
2dtb4qh2%u+5*e<0W(pzIbeV65rcjw3+wZ~026ITK0NPav8yZog+ye#j|Ve4N^6t!5!z|Rgxc*zW*Mg^^X6!OQC>)S0FRD}-ilw{rgB)Df@U
PGHT*a*&OFDr%|WZiPdnHr1|h4fEb!G5Z$w08To$zh>CDs}&#%d{W`3b79NoTqd_S{bE+5J#`O^MtEvE)t(arz>>ZGm8D|L->3s<KAV`}gji
`+Ns$6gbg%PVas11Ah=^{Ms;Am>cB7kaq(r!^>EJ*mLa?l%y}%&F7T|Kn)6*=C_9{MjcvD?R~fk>9;+yBSxT*j~cMLqJDwyf0WLr2D|K>tvT
c$(kc40iMuOB?N3>S7gym(M_%I0^AB#I;xv)((|Nrsnl3dT#Ye^1;_{|{$xo&3CjSVZKtjT>^F##Z0<pe0n;A?heK1U^Z=a+pz01Uy&3^00M
#Uj@kQyffd=v5R6LABj$lLXBYz8=y*Dy<Wb^pN?D9b6w8e)f|1I!kwR^Hm&5gwsN*(Cqf9NByM6L!4A*dPS4ryABaa?eky&c3RZF~kiK9ol-
nQ|8=BxpsfVt8fVKmYzIUJ%sen;1Jl0ona(@pC4W)~dMg`9Ld7wddifB58-`w$f7CWd+p1fYYRX35{mFRNK(*%_cZFoDWY6a&AkAFMWwmg^)
E5;Ayc_%OYz3;_^vel66XStW~I{CdpRqdPd4{-Xn>LC3$~ZmP!%f_R{AVn(I9=6VZZ1oT)P$h{)w89NcSDvCNwOTLSMgQJ4-0Au9P@fZ4NUU
BB8eI?)w}g6R$o@4zPHAA92iYzQAybm}f<(1dcw<?R2Qkm9_AC$RkuFS&%kYOo;Ho+b{@rL;^J_WZaaA&y?$tOj%X;{T?e)lp#^AT7=d=NdD
v0~IE*Ch^GQsG*ga_3adNT0fcrn)$eNOl<&FOaq-+?ha+Y6Z|8C%F|gU2bnij8e)(aF5z>8oA;j}aHo&{Fo|3`Q)8(ld!uu#ij)#97q2Gxz?
vN!tM4s%>B_e~dK}|0sV_(>coVLJMQrD#=Tz?R<N|Mj7bXMcp`~#ZZ056y7Xo+o7FMeb0*0_UMa<%VaYQ~ApT+09tSh#qCj3q=AJu8#bR<4<
>w@S4qIrP#nR$v43T~lt?AdzTcW&Np4b5RD0snkIRIAFK=SVpS5GII6Z^;`kOa*Y&VuzNIn0@3~hXqP(n9nBu9q&&u0EYaA&@b3(bbkvclER
aMh^kiN#ytONE9wA`btvDMcqRb`Cp^9r80L_}Pz2l}{vO%xoZOTbCwDB9LM-NGPI-ypXVNg$CjSapRgH4A`s@lZ6Yf&p;S^zD!6c!~-wCY(0
|}s#Vm)Crb*;!I0ESU(3)3;b@Zl1^xhzZLu@Le1o3^+On5z?|s*Wz671Pp)%G4!-*DMfW#Am##K~1NMwU{=@ar;Bf%U@gd5kn6_)rm)Z3>mm
ZB}B{lw`_kJqX!oq`5<UrY&4!&RmDCa25|)OV;IO0JP3@)yV51VKB81)fAU2^ipiFJMIJXEHlMyFE7|xaJ0JtI&zqDBb1zlyB_lbh=4_ZhM7
I48cIq~Fh<NbYO>lrycgBCy<~#r;i)0GK!%HRKhq~t)FSNq1J)M1S1?IH4>m%X9<m-DS<ktKw<`$(NkT5p|B@zdnIQyJP`KDW6BT7ijR@I7L
dv>XwkVv{`l$LHu0;8_7&>ki4ca%o^TR2JB%QJ>F4witRl^F|Vae<`V`)BQQ{5>CV$eC%7B?&p8;J;cX16yMYgbK+EC~PK@^mK0or__ym)@R
;f=QQuhU4JF_m2X3xFYKSK&KH!`|Ic)`-@H;hzhg|*m0X&(cABkGCU07|B?PzX&-}SnjA;~?tZ=}UY5-n1_Wl8}>sZFn4|-7ORj%(;Vb~@6w
{yT4OdQe&3j6+xB7vS+wH6Dmk#(y!s-|tmQ$+gOw6%9mB?4)f5!<%G%Y%3ShAIb&r5BrA-&n~OT1cZw9729HX{j0jlTs!9(hoZg1EA>`k!3?
))4?4mJWV0z9c<F4aO;USCu(qp_=G20B>_98YH~O!MBgd5twumU^uc&?z%#~@mUoFuKfo72f_Y;|M)f8B<S$7@79U|`PN#}~t&T6|G?q0OI)
gX{4IC?C1=SbMA#Vo7B><sB1iqAyt>{uXILA`}F4^Pcat>t@(Wyk83vt$}Y2Z`$CR`=|Z>q56?nTMIPsaQ6&9LPxAp9I_WPT2Q!kqoy@wd{2
pc&7HBvM<w`$%w^+p0;TTls!tIHv#4CO3XN?7J;;M4@GiZ9;#CZ6vmy+Xq5^Cc)aL5FBPiLwsI8FDemx;KS3~`CwdTT5)vSw2dSx3nc|Nw<V
@EJ|ROJ{rRA09&?dTn(-J@o*M~8Ae`0!$9nW6+O%MNi+PD2^(AO9CvgE2EQ<Kd0fADllsIyZFHwRh{)V!(Bo%Z<%_rf`k|3Hb#!LyEl^Q)a-
#b+7L6JVyU8qQ9k8%Uoza;Gp-MO2brcIwATU_b8!2^`#uF}iWcJqSxK4uBqkUr!0szxLV@pHr(ynfl))jWJ%u3@=@#*$V_M4fq>upZFn5#K8
qLkm?T_FwJfnS`krF)C4SEa1#rznn!E<T9w5R$YukOAOLqBy5YbBn6aHcEdLpmX|!~l^t62Q#yX@_Q{Jrj8U9I%ot-!2+?{Z1|<6&(i{;=;=
`fUV=^FzSEiPww9HVd*&nvEIa}ptwGv4M32Gz)*XkWX&rdx=Z}phQh$p6%p6nY7R$#B64xXC}5EjnqYbwJe{e<Xa(hPUL4xJw$<`W8lSIJ*n
YvH(!FnjQ-5KE#<Y2szwBmr{FU4K)wVWz2Jwk1M`7bAEg2E%I<S!LL3iYd5X&`ySBl_dVXzRKCYPf5+OJ8ZOa<0<`_H-q|j54{0np|dP5s-K
xND%d0dyvzPc?;gLMC1oJdI^K}YF%%$3hQYAw$T_<c{nSZC9Xnnm|6GeY<BlNr-KRhBrUJTGfe3hR8$Lh~o2Q&>ks;VteHM`bBVZLjrr3W`A
aL*H@87kseBw|;)Mo2YR&h2`qh&lAb;I}?Bds4>CcH5IGC@*X_VU942)#83SDC|P-w_bdP9vv%z3Li<BQW3!=-b<kIs_tA3ww3|T(<eD{8x%
xVvGJ*Ekph8+CA}BBh~)D*OKG^rkJZ_hjPlon~x)@%Y8%qm(VF}m<}MaVHMkABN*9jzBV1}>-IeQNNcnCVD_ajnkc>~*WU0QJR%Z)4eOoRBk
H&*2WoxIOUbBL=k{~q$fGmX5KpDk)T@aGeKdv}2-HAtBMhLbA#5DG43X0hpbYo|)#=tv0`=syLD8j(v*>wYjWY;3BlS5f(cnDi--p(-CHRjT
F(!rrzQNYRd3QvEQ8c0>%-%mBBL->UtxVog_gwYePpeZiB%?m8nAx8ph)wxB;GO-j`VX{mBl?SmpDBs>Iv2K(^FGOYf{1sJ1kI)ECW{$!tjj
k!7#_v*BLhKrB26rvY7UCkTJZ=%C4@}(^=Ugs0o^_e?BC2)E6C~LBmF&cu25)7M#Ud;x|UPT{?sX^>hZ0R$Dr`-LZ2yIU!{nkBLSw}TZA*Sn
3oo!=Zt`r#LJN(x>;(WejcCcD*-x$3;dCzBmSDNSA3Cv*kfQz7|Ktzw(BHToui;E%&O96#x%WlDA4Q)BLLQHEBCtJw&ni?H8gx5Jwwh9eIg;
{CSKwfL3%vLr$s{mBmYZdGv9%_-K3JOeY%qar{5u6HSS`ZIX?fSgn^NNY2}srB5bNpS<VY8fS=1#&9Z3Of*F%_CgT=}oR^{O;C@Om#I$!Jq`
*~Aczf<zwVvd+<#W(G48~AH-LXUH-J`HM4!L{-&K)8*35Cv^ZOcUt=+*;?{}1jRza45f3`m1p=t-egoDW$L+9J{HUq3jO2PrAIV_K6s#>}CJ
#&F=}Uq05wX`6X9pgCe^A{*P&w|Z77aRKXGRsduLu)pZI=eS)~>}Zr<Rz2i)pVxyT=)U8vOv?qB;a|@0vx=1q0I`>7@>!i<*<S}d8tKQ_JTo
E=7sDxV#{Kj%3#g0rNeOw}^K>qE9p_k9NbPjA6h#J7cOvvfFf66x)U^!IJmBqpd+{c9gv4wYIE$eWT}@F)I}U?RA_pJlefoFB$T`i86jQXYQ
zea%Gz|os6jQ^>E{JFWI{4ip`W7`h+(pa*)icBQWWCm!KXr+=w6a-2aHJv(6+PCLEr22enR%%I{j1AJVQ&$as87`<qAAbuO5&|kr3)2w7FgA
K3?lsnP97~K{I>2&U@n(h@ioh5){41O7mCuW5%B0C{ADh5A_37o=f&MF8K>L4aX)?@&0!RD7Qj9pd+$=Al)lDLSq1kZ{(tsCVi$0-XyDQSa4
5wQS20M5!NE;&+40T6vA`7;&%Yu7>bzX@YlhU0gCmV50jtiz(w*2MP}xy2U&i5Ul*#nJnj-%`zVEU~-&LKiWh@(0_i$e{<PvTgRen<X=z&GY
BdG?dA$D3z6K5Qav|~r5+$-agw%5}()mJlv`8y#*-cO(Gjwd0W&^O1mj!^0<A_vzpgbeKOzhL>(FkYmATZLJGhX8U<Av>XDs8(T$reg;N+Bz
u!1(at?N-GKfzPf?@VT(NJzy%@CC`I;t1s1SebR*7V^H!RUjDClb8d`L%jL7~7H}cmPAsz*(LxF=2nPY0hT1PlEQV;a5!{IXlOW>G`uvQarv
UnlqcuQiC-F&~eCWFk$$QjzWG2jWSS15fXVACeRDhC&qArBgxvWmN58(sk^)L`RkR=b|KErkh|=jI`|Qb8rF>zg6-uv$;r;{PLQbl~o%3Jhk
2XQQgLs2BBvk8BnZx;zZCAqSVoY?vQXtxXDQ)l0N!cv~de_zJGe|D&>^&`t$2qH`hn(_+RmpY4-~>?w)DNzg=Ou9Bw~yA&r-^A1ZEI-=FFAp
_83({|?AH@oc$O&{rs-k{>&_#7Py4*fDtwKeFjo3bJN=ifZokj4E!c)c4`EtrZZ<dc{L97YB(i_=c-!U|JSApz<S<*{=z&{fxB-c?vQ-K9Qo
Iog#Te|ZI5Y0!)elBps7b5f~!sxKW5F4`Lqa#8o7NaFILe*LCZtJI-UR3g>PAprHn8cyVf4uSqJumn*HKk!1FO}pZBpK_8INd_sYR7fHJIf5
s4n$#9IZ%`c7kA9H&PO8KMB>}(c0y%V(-ZoY%AbTa)<Q>f;PkOy9pT;4D^;<mxtp_zx-5!wE{&=NzG$5S8x{%5KQF~2vHkX+ONHjA0E5COpK
Wo@=38+1BV4om8r$v`or^pY?oVBPWLytl~{N8Y4(cDjXk!<e-vi2Py&TE!JQi%Cng||gkzH*X!fGDDwza|W(n)}7`n+d5jARgA&(;VH{Rbif
Tj*G{RYtAf$-mnILC?Y;-L@xPqt{~??dp$+ibB{-#T1+pLBlb^L3M-vzF&f73g55yqxv3xzX>-;j$s(kA7qkjFGZ`x5)0VL-=olIgPUwdEFm
4VY^QcaJ1hi5fNR`%`d#=O$7)%s;Ev41AKV}vEfg;CDAP2GPCv&**Ic$|9cMMD5<%ra*c9<$?%ELDVtW@^?ZXo&DlFy__yMskn$K(v>ffbof
=b+`c!R~rwHp?a@+N~f1)}E%qVLlFM+1UZ9j=c6!UPtcHzQf<14$@}|%ml3<{O~ifaSweOHA~d}1W*RyU7Y<Xn5CFxqtiI_(oiO_AOY#B%8b
e50}eHV<f<Z$$Rw!=Sreyma0_!$_>>qJzaaj4Dt-P%v5rf=m!mYnKClvURd6=bY>wew2)USYb<!XJ^TnB2>aCYVP%F-3433Y$ncEad@uos<V
8o;Gx~Cf;|2|96H-29txZ8vDQ9=$jB*pi*AT7de(~ziZLP&vBA9*{;Ie<!rUv2XrVBVES4IMb+x-0Kx{79!!BjIxtAD`HPAngX1$)KX_Ps{l
Ptv1b?yj|?e&yH$RPFBejA3Qp;tbC3u+Qak-o`~e+fw978O1Z#`A^ZOHMVE0IAJ9=lgbr}Y8otTxCX(N8p9)zId>>mu6cDFS;(uD^A06Y}jh
1-uv=f1Q{5vmpO|_SJA2K67R_U+aGW-OmALwBLcFETwIai)1{qnz{tBVQnBrRwY=0fJ~paz$y9}dwyN_uUgos4C%9cm&7<U1Zqy&(*k4qz!C
vt?}BAM{V2yE=ocxq9WYj!^<L5`zWpRV@fpwq$>oYj`dc9|u-Us}<?_IOl>Ma|mS|e6EC{SbkKEoB5Q2O*CbXANn}cvkAf@mWfJP6&r&0Y;B
TrEx3dM1Q+92@@Gr99|NHQ-p*}N-}$eLI(fEuDA|7M7@TIwZqvzd-YU5`AN?hzDjrqrZTQBx(HLo8O7bgeGKhaCs!11RtP%&j9|6ko`$~Y3q
9tOY7CE>_{FfUwgDqQM2_WSL&gm<hAO4rixJKaG*irO9_dNYL3hoHch1Q@H=>~T5yx$nL9{}QW<JGbe13?oFxr>biQ&e>_|A@R&i1WT{H~fw
xAOB8|b6v11y_Rgjaqj@mRKp_t42)nS3wHvhG|h?V9&ecuWgB`~Dal^Sgln{l?L1g$W9Y`>O!eD#>FdHCsIrybOj3(U!^oXrkH-@iQD`{jc`
NwIb~C}}a7G?B?K}LkPyM{$!?YMOvHPWxpBLF^KMU$DJWi9;n;z8}eB{ojp5GV&<<Sm?U%SLFL{LlEfwmUO`U3_Z9vc6*%C(k_ybTJ>D~)P%
>^qr1H>*JLY@!+II{ca*>hckGhWb8Z==G5^$T+kvce1NsQC;|hf3b|^HHIDyK;!MkCV>^yY>V|}a|I&&4?q%1{2Ul=d<2N{O&;~GICja`(nK
BraT^!dh7GY67Nafc@g!Tjf@+8O9tM9y0o_7CUAWCKZ?w`+q8!S>a#XZXKDlgkAE{y<`ts^#S<|m}d<cOm7arWY;MT&`f;<mc1jVFuI<y`GE
;%{E`e(cEG72_#dH<8Q&A(!C<Rvq$PgOuzAs+pQ@KoWCPMRD$7|`)w5exi*_H29f0^5gf`O#wz9s!O7<DIbCMO_fA&rBlmqlEJA6Q)$OcA6;
SgTN;q{>yvZ!zR;wzx?f_V9_ewv$wKRUh-V3p`SEHH6|Va!bfeGWNHqdG?B<X?cCB(v$XC-pNzTU@EhYckskkPpu2mmuvKZEv^EiHk4hd@!~
(68^iii;xhfL|9bT{x5McGPj-+gUP5pQ=?>%>+Z2+D6`Iw&R!LuE<(Hn0Bu#0D~))#w{#P7PswTfX;7^Il`AW`sL9WE2)oc@SIEq3l-3CC@6
s^`Q6_d4E;${TVA8*v@nZ~Xn@p+6H{w2g|Cf1Rdrj5*VehZfkac|P*n9TsCFux7G5KEF3gW_trZ=C3z5>wra_+@ulwJ|`XSzU(u|yCiIkh-4
#RkAlupp~RJ`xV+-*xt0-(9SYn6tzH?~+NGd#G$x-0u(O}7WE+)vsPxn6X6POFq+H9B8b2vs>`DnoPu_tXnVaSK$HF$^ts~F79R)%|76xw+3
%7%f9(g}HeGauF2-!1H`NYf(xo{o(^+OsHK-ty(kGnWQ-LpU<a6hFt=#XxP4%X0m9RiBhNSDqzo2YsW;-h!Ky2@?o5v0+53njC56|)`w3~=6
kzH;qtTYzOD#|gVNgcl0!5tM|A{MjfS9RWHQQ-UhQ5zaROjiwS4ET+b)uYq>8XlWFsYEK>i4?KvM!R&n@`49(yPlrfMBwp+cu5`q~Y<Qw79R
Qb3xd!qWx}|0K9nf9y;q`PU<@Wu3%yX+z`bZp%D{s-C5SjYPnSmr1stYD!o?<Z*C_B_`I9Hn-NWpYZE6#zP*x+Nnh&CEbVCv*$#*w?#mj<MY
9LQiugjAj6^R!IwlHV;XAXFNmv;XA<8ovdO(;On}9UlLFylI4(fAKvszUCOWkbE2kPaozeGK(DLR-EP8lC!xf3c8^6J7$M;k^LmClZ^{#XG#
AY5V`cVboNwN<YNX@A>&&&TrX}lt(1=^d4pKu9P>WAm1F2lt;KBSz;ZHEu@~}uugNedZEV-XbQ}l&4818Zu$c|Fc6wpBGP34chze8FK;n7bu
v8rR==lBg8Ec=sR?pR@jY1J^rP)C2y^Uo!5BGQ+1JI$f#xhMXT?^Awz^FAzpJ}ox$pR3JtJIC59Q_$0qDO%jFXth67JT37h(xv^ys{9^iBvy
66&wN3__&~+^s7HLpvOS4!hnoQHTA5xB8SckbJQIEp2OyCviNWe^XXG@s72D(HOh}j#qy0DC3|=r0Nmx;<25X^p(5qjmyd@~eY7ZxH}kP1t`
tvU9RFBky0QR|fB5MyuF+|4iZP1pk&?zci(eqG9~)@4ndy4DX70lmP2<?y>w8#qDkuGi?%_O26&tXna05aCxxLdpyYuR}E4QA_{Lje2gubrV
9UC!*o|fVh?x|>$Jg(-$yUwIMruGv4R6k!C$Q#;&ogRN-ZToip$n@R7d4-M|6(+P7yyTJ;Z5tO}uYx<R`6l1BwC@A}Lq<~jcg1rE!m{+bI2-
O&ICJ8i6O`u?6FbIPgyn@2tx+K`j%>)!3L6UmTR5Pn&{r5D8dhN<II8<H{bh~UMHZhMog4SDb<m&kBF6fo=y~VQuGEp_Dsv0QP6g@vTpI-{k
=!enH-L~r%iq|+XzY9Wo!v8^JUwjk!W;Y=knD}xTgp#HOpGq(!Wg!@oA%$Y6Fp-d^&0|fhYLY2LW%=i!#FNaocpJ%Y}wy8?AS`>w;TQ~RNw^
Y##uvIji6Q6t6z7|2FIaLQ8Hg~CK~}Ebph%<TUjav{}iZRv%*V9xHzx(r#`D_Y#aY3IC?m|8vt_Cn{-_P;GfR1%i#)i?#ar3eH#FV;w$Trn6
H_5B{3c&3U0yi`xP*nzya%QNE(`>BHjDvwgurumb_AEfn&;cR#l`yvQcqQ8a}S~a?G3;PJkJe(beoSSR@U~b{AbzbH3#o(DNl~;HemtpR1Er
7QM4E(&>rGR#k#>v{V`$449VdT2A7Pu^LJTBEmNXiG2j1dHt)}M;hulq2tBXSQwuQUpt^k%ygvd;J^*r)h(cq8Vzi4uAXR`MLN2M?x9#6siD
V#_E76TuJyAT_41@0nR-rFNmW~!Ju_?KvfLwyn^mmJEG!xZFH4R|k<lsWR;aNv^bWu{S2)-rc#(+(P#XJRy>^E9LOh&dvmtQIpw|6@I6FuJ>
-)I58Uoiv+J;}N+B&AcLe#c|&==-b>jIJV%IxwQ{otoDKRhlnI2~k`oaX|Ii3@kMlVf<;W%3#UO$MDxl_R%OVS)JI@mwhrJg1XJ4F2LFR~r8
Zd=Gwz%hl7GbzWxfdR%JYDDNdRi4xBy8UUC9<}sHWL&Tit9J9p-qCH(E%+QDxZfgM<j<Uq~LrP<*(S<b@0A|z5@#V>(p-n0>cNs+|aj=7J-l
B>e-3d+627_=XYeGh#?-0is%!93x5R+<pzj4Ew{8A;@EkI&ty=DkN?HM0hs`*uy;M;TIvW2?cooS8y()$EF{P`Fe=&u9JVq&w>YXU<Kn)(y^
gLv_i$kbB#ju{Rrjl$~d;pB?WDLG@9IxngPPGKruo@?_N^?E^l^^bw-LXQ}vcMBbrVdS1q@}kZL0vQHiqS4-4DsA$O!qnw(?p%1FIlqTcgWE
0{`$V;Vrfe&T*l(WTluNp}=xE=(JoPxTVi^M5Mt}m*`-J`Ws!*WjC-F9gJX@@|ab-3c{oz(gTkn%^CJGBC*e7B|>c@#@i?qZSq8R~4FwL@#e
__rWF!4vgb3e<;1M~mH5?hrS{|(RFH<XecOI)k4N(2llYsg&Cmt(=Pvl#%9o_pI?vk7Ap`cXr;s|r105RW>JIlU+tlvY%*ZgF%{Eu@|ZNMgJ
WvSd?9s?7Y=7(k2mL^p*Pf@p{RVVM#6iQ3fR00KZt$r#X8OWO1KwOP-%UP6~*PnV!i2@I3(Kg}2%ea*$FOowt7Cz!T?Ss!~LY^u^joaqi2>i
g*GvbD*8c%`9V7thWv3T2mcw33p27z~B4vSvt|l!1;m?`@cv4rRrxe-tAy0~q$kD;iBXZ}v4)l9~C(SqqQlr|InRKQ|Z!daJQ!J6pQB$QIVL
tT)%Z1uLelggGx5`}f8z53MAtI7ALe2I^20p#YO}r5^`<7y@GN(Y|Q;9kpI7!hK66kVBb^%~<T-Vi^8D@O;N5FWZ>76ewOt|89JYcLo2~NbD
E^2-YvW**8v)W<qB|UY1jVkV5`ig~;z1|2>eI8$zcXnnd4WM2Dsd)VmTQcS}8S7jiy)9cZT=1`9Lj^xGM}dJYN)58xF%7pysb5SFU}vY(oQY
Jjv=UBF%JW#_IQ7cmHshz|Np@Si*eWKxATjA69JSuU*$7u*&ZBd6e(p`4fXVW8#)3oNyLqS?M47ZmSwT#EKA6QI_!m^x2q<36gtkK@?47x1q
=7t2RJG+i^(NpDHd4jo<A?xH+^7YO6<f*0PTG$4G-hjrvPXLB0o?Ox{`7x{q!Uu1rMt5i*Z;4Yyz?%NU-DK)9D7X!f?WwY*nS%o6Q07MWp5`
$DTRzqdc7yUw$wTBrR+5VxN5c*je^CFD6xZAHO7Xg!n`Ci+#@6MkJn30c8)3<-uuYd^Q7yjAYWMbdR0JakNe|>B6ii%kN@B7of7XYYeV`D{c
gvx8O7(G^B-5MbRl#VjP7KLO<{PG~#V$K*gsr-@!7C-D}`G~3(McG5A^A7YcZvaYr?fKbUIUL0p6VMjTHGo1R_nJ7NN3rQXu&)qJ_<G767Zx
1I(^eI;GQjhSWb)J&UGT%QsU+Mb7V8*6DdbRCP$I&BYr_X{yhKANnw(%33&?inWS4A-EF2|@WZhmqp63u6`5PAZbM3~$jNEWU_+^yv!qY*3=
rn+$vlax(M!xFh(agtu6%EcYc#@QWVH$L?7W{{nC-yuNq5Z(zP(-kM^(kos^4&BR0q*d>88j>M=LUFh4*-=r9f^W6(Tx`Vncla+=+LSHKe?^
`OP0B)m@}1Y%@zR0MwS|ZuLxo=4b*JPD6fxmk^=E_7XNUy!mQMCW#FAHQR|2)qc?hZireiKPSB#TAs(Y5g1iQ}mCLh@GZmRpS{26}{Z2HF3A
DvZNt!_TF}V?-1!74R9}}CuLFe>T&s{|WP1nCaxVi5#$rb6D4Iat=vBjZjt(wqZ%cosyp@n!A3?_~yf8_y&8^1mn8>xax8Y!=L_!aj+hf0)s
b-;z%n_)1*!Jhh^9f95z1htNhH*N@`nI!X*(Jx2_Mw8oy*%kbqCI_v!43H6A4CXcz21eMDUzHdY0nYiv-ptzKr;qU~1sZdDzXTR$dKLb&g|d
q>e*89jC)4;IWh^Vb_Q<yt0I(Y!thk2S<vCoz(1qZ)6>pcdTNHt@r=9m+s^o=Js(lWyB|(47bL<pCQVlE6&GA;p_24|M`SqUILdla9(0-!Zx
0nmvEwCJm`>F-<op#FJ6d1Qrc{M6fDyKOf-LS-5Nw_Qi))ekhjrA7ws3jgkMT@)O3cHOUnp6}C99uvnKXVfOdfK>IRXnY9V4cbo`F)+rp0-1
g_7|l%cIKi6=g$Cw6a!K2Cmd5We(B_hZsU`Qoy^Lu8WjDZi3bb#{e|#68HIuHzwH$|vnmt;G6K{aE`*4}B|~Iv_PD}>-LNDS|0V5G`#@#w3#
R?$DuGKtPwcb=6Ku*tHIQ!t3Q74*z8fI1Er)Uq6S9(bMr9~fa69fL=ep6!ji-yr6DBF_OCP*mwcf{ThngUKPGS$N6Xf4>COxfM^>=NIp2>gW
8??%^6Ad$aW7Z@>V%s1})@=vZBfz7=6ZW9vRKYc`)H2?;g*(658OUs`69j+7t)}H?sa<yzPM>qDP^MSg6a3F&SEOfxveK$s7I!XBybO+Z69I
y50YaSPDw51L*RfHk&$fp76aMa8j)2KYL`c`UJvIdcH?R`w5`Tk`yBQ0jhf>;+H34tXqgSsIrO_L-lzalt`<z9qbR_#$H-8c-S7Rga@To&b#
f0|FZ<5&opc3NDBcQq{VkT~uJ?k-Ki$Tam5)CJLCmo51Y{e%zmX=AlI^duZ_P8fDxAF(kX&dk{-mQ2bKl>5{8ba|Bmi`kjO*R?%6;}>(wG#a
s;qXRoWy`{1#?H1Tf0URp5&=M=-lf+oHge6wN3GZ*x4Hci{~k|Ctll*DfPDO5HlPC#imee}s~A9XS=q6%0;0cbi%O(u5xl$yw#+6TOI(Ro<o
MVJ@$L~D*~9aFr}G!~7~#6H5pLOu5$teJZ#9V^_MlUA&dPiF5gic+<ujTd6WS?VYxP(OCetQW5&Ct|t$oa>@ecG=q{swVnxYW`EWl%N;)QZ#
*|Ti%30#xQ5&n6(5XrbUlN7=?je)ilc?%H$l%(Hv!DuAl`Kip0jSS{+5SQedV>gW-Y7GO_8?~Bd4-h6=>j4N@PqDp+Cw7vx6FCs&C~z!UIst
0aN&=Xb&eQl135bp)KCd5;D#R*rdG%=95cyRwlFqFSN4$h<1#3`2$`ArZ5`m;a(ygt!(+U?BL1hsBX(s9PP-=ur0KW5@A*-4Y0EC$Q*n9nti
|a8DisRmN52IUG<xi#XSO?q{iZ8Xe4;-;}7S);TJ=F6(Kc7-@59{?4>6x~T@6t9H5=z~;4+Y!WFJY7}wToi&sNCl=5Bum^^-dw5(Eg4Y`$v1
&4*?#UN@nkoIqh<t+Mkv$5C1pAZ9nL=SM)X0p!a8_4l=l+=?9qYF!r;<fcn`E+>3CJxejHM_^MY)si6)CGq1sZrlkh$<W-E|zYh9B_R+y(ab
KK0L`vyq4goN(EsJBS0ZY`%mou3T|0;|ZBLz^bV-vEn)9ei<uLJmVIOV{V2p7AP4dmGtvtnsYJ@k5*$FU6rBdm4Dt17CRZ*{Bv4gD5Q<{Ht|
o~`+#;!+G*@zoTiDW|(jlX`m$z<nyWSfXNnxb51i3<YR_3x%PUdGq8}1PuHs@{ipTM|b9Ai;oK|diJPL)}aHu6$1<4LVuk8WthsOaxw
"""
# 1. PURE-INTEGER OUTWARD-ROUNDED INTERVAL ARITHMETIC (Box and CBox)
def make_ctx(B):
  """Outward-rounded interval arithmetic on (lo, hi) integer tuples at scale 2^-B."""
  ONE = 1 << B
  ONE2 = 1 << (2 * B)
  G = 32
  Bp = B + G
  ONEp = 1 << Bp
  ONE2p = 1 << (2 * Bp)
  def add(a, b):
    return (a[0] + b[0], a[1] + b[1])
  def sub(a, b):
    return (a[0] - b[1], a[1] - b[0])
  def neg(a):
    return (-a[1], -a[0])
  def mul_g(a, b, sh):
    alo, ahi = a; blo, bhi = b
    p1 = alo * blo; p2 = alo * bhi; p3 = ahi * blo; p4 = ahi * bhi
    lo = p1
    if p2 < lo: lo = p2
    if p3 < lo: lo = p3
    if p4 < lo: lo = p4
    hi = p1
    if p2 > hi: hi = p2
    if p3 > hi: hi = p3
    if p4 > hi: hi = p4
    return (lo >> sh, -((-hi) >> sh))
  def mul(a, b):
    return mul_g(a, b, B)
  def mul_p(a, b):
    return mul_g(a, b, Bp)
  def mul_int(a, k):
    if k >= 0:
      return (a[0] * k, a[1] * k)
    return (a[1] * k, a[0] * k)
  def div_int_pos(a, k):
    assert k > 0
    return (a[0] // k, (a[1] + k - 1) // k)
  def sqr_g(a, sh):
    alo, ahi = a
    if alo >= 0:
      return ((alo * alo) >> sh, -((-(ahi * ahi)) >> sh))
    if ahi <= 0:
      return ((ahi * ahi) >> sh, -((-(alo * alo)) >> sh))
    m = -alo if -alo > ahi else ahi
    return (0, -((-(m * m)) >> sh))
  def sqr(a):
    return sqr_g(a, B)
  def sqr_p(a):
    return sqr_g(a, Bp)
  def inv_g(a, o2):
    alo, ahi = a
    if alo > 0:
      return (o2 // ahi, (o2 + alo - 1) // alo)
    if ahi < 0:
      return (-((o2 + (-ahi) - 1) // (-ahi)), -(o2 // (-alo)))
    raise ZeroDivisionError("Interval contains zero")
  def inv(a):
    return inv_g(a, ONE2)
  def inv_p(a):
    return inv_g(a, ONE2p)
  def div(a, b):
    return mul(a, inv(b))
  def div_p(a, b):
    return mul_p(a, inv_p(b))
  def sqrt_g(a, sh):
    alo, ahi = a
    assert alo >= 0, f"sqrt of negative interval {a}"
    lo = isqrt(alo << sh)
    ahi_s = ahi << sh
    h = isqrt(ahi_s)
    hi = h if h * h == ahi_s else h + 1
    return (lo, hi)
  def bsqrt(a):
    return sqrt_g(a, B)
  def bsqrt_p(a):
    return sqrt_g(a, Bp)
  def shift_out(a, s):
    if s >= 0:
      return (a[0] << s, a[1] << s)
    r = -s
    return (a[0] >> r, -((-a[1]) >> r))
  def from_hi(a):
    return (a[0] >> G, -((-a[1]) >> G))
  def babs(a):
    alo, ahi = a
    if alo >= 0: return (alo, ahi)
    if ahi <= 0: return (-ahi, -alo)
    return (0, -alo if -alo > ahi else ahi)
  def bmax_abs(a):
    return -a[0] if -a[0] > a[1] else a[1]
  def from_int(n):
    v = n << B
    return (v, v)
  def from_rat(num, den):
    assert den > 0
    q, r = divmod(num << B, den)
    return (q, q if r == 0 else q + 1)
  def from_dyadic(man, sh):
    return shift_out((man, man), B - sh)
  def _atan_inv_int_p(m):
    lo = 0; hi = 0; m2 = m * m; pow_m = m; k = 0
    while True:
      mag = ONEp // ((2 * k + 1) * pow_m)
      if mag == 0:
        lo -= 1; hi += 1; break
      if k % 2 == 0:
        lo += mag; hi += mag + 1
      else:
        lo -= (mag + 1); hi -= mag
      pow_m *= m2; k += 1
    return (lo, hi)
  PI_P = sub(mul_int(_atan_inv_int_p(5), 16), mul_int(_atan_inv_int_p(239), 4))
  PI = from_hi(PI_P)
  HALF_PI_P = shift_out(PI_P, -1)
  HALF_PI = from_hi(HALF_PI_P)
  def _calc_log2_p():
    lo = 0; hi = 0; pow3 = 3; k = 0
    while True:
      mag = (2 * ONEp) // ((2 * k + 1) * pow3)
      if mag == 0:
        hi += 2; break
      lo += mag; hi += mag + 1
      pow3 *= 9; k += 1
    return (lo, hi)
  LOG2_P = _calc_log2_p()
  LOG2 = from_hi(LOG2_P)
  LOG2_MID_P = (LOG2_P[0] + LOG2_P[1]) >> 1
  HALF_PI_MID_P = (HALF_PI_P[0] + HALF_PI_P[1]) >> 1
  def _calc_cbrt4():
    lo = ONE; hi = ONE << 1
    target = 4 << (3 * B)
    while hi - lo > 1:
      mid = (lo + hi) >> 1
      if mid * mid * mid <= target:
        lo = mid
      else:
        hi = mid
    assert lo * lo * lo <= target <= hi * hi * hi
    return (lo, hi)
  CBRT4 = _calc_cbrt4()
  SQRT3 = bsqrt(from_int(3))
  def _exp_point_p(x_int_p):
    m = (x_int_p + (LOG2_MID_P >> 1)) // LOG2_MID_P if x_int_p >= 0 else -((-x_int_p + (LOG2_MID_P >> 1)) // LOG2_MID_P)
    r = sub((x_int_p, x_int_p), mul_int(LOG2_P, m))
    K = 8
    y = shift_out(r, -K)
    assert bmax_abs(y) <= (ONEp >> 7)
    s = (ONEp, ONEp); term = (ONEp, ONEp); n = 1
    while True:
      term = mul_p(term, y)
      term = (term[0] // n, (term[1] + n - 1) // n)
      s = add(s, term)
      if bmax_abs(term) <= 2 and n >= 4:
        s = (s[0] - 2, s[1] + 2); break
      n += 1
    assert s[0] > 0
    for _ in range(K):
      s = sqr_p(s)
    return shift_out(s, m)
  def bexp(a):
    e_lo = _exp_point_p(a[0] << G)
    e_hi = _exp_point_p(a[1] << G) if a[1] != a[0] else e_lo
    return (e_lo[0] >> G, -((-e_hi[1]) >> G))
  def _log_point_p(x_int_p):
    assert x_int_p > 0
    e = x_int_p.bit_length() - Bp
    if e <= 0:
      u = (x_int_p << (-e), x_int_p << (-e))
    else:
      u = (x_int_p >> e, -((-x_int_p) >> e))
    v = u
    for _ in range(3):
      v = bsqrt_p(v)
    y = div_p(sub(v, (ONEp, ONEp)), add(v, (ONEp, ONEp)))
    y2 = sqr_p(y)
    s = (0, 0); ypow = y; k = 0
    while True:
      d = 2 * k + 1
      term = (ypow[0] // d, (ypow[1] + d - 1) // d)
      s = add(s, term)
      if bmax_abs(ypow) <= 2:
        s = (s[0] - 2, s[1] + 2); break
      ypow = mul_p(ypow, y2); k += 1
    return add(shift_out(s, 4), mul_int(LOG2_P, e))
  def blog(a):
    assert a[0] > 0, f"log non-positive: {a}"
    l_lo = _log_point_p(a[0] << G)
    l_hi = _log_point_p(a[1] << G) if a[1] != a[0] else l_lo
    return (l_lo[0] >> G, -((-l_hi[1]) >> G))
  def _atan_point_nonneg_p(x_int_p):
    if x_int_p == 0:
      return (0, 0)
    if x_int_p > ONEp:
      invx = inv_p((x_int_p, x_int_p))
      a1 = _atan_point_nonneg_p(invx[0])
      a2 = _atan_point_nonneg_p(invx[1]) if invx[1] != invx[0] else a1
      return sub(HALF_PI_P, (a1[0], a2[1]))
    t = (x_int_p, x_int_p)
    for _ in range(3):
      r = bsqrt_p(add((ONEp, ONEp), sqr_p(t)))
      t = div_p(t, add((ONEp, ONEp), r))
    t2 = sqr_p(t); s = (0, 0); tpow = t; k = 0
    while True:
      d = 2 * k + 1
      term = (tpow[0] // d, (tpow[1] + d - 1) // d)
      s = add(s, term) if k % 2 == 0 else sub(s, term)
      if tpow[1] <= 1:
        s = (s[0] - 2, s[1] + 2); break
      tpow = mul_p(tpow, t2); k += 1
    return shift_out(s, 3)
  def _atan_point_p(x_int_p):
    return _atan_point_nonneg_p(x_int_p) if x_int_p >= 0 else neg(_atan_point_nonneg_p(-x_int_p))
  def batan(a):
    a_lo = _atan_point_p(a[0] << G)
    a_hi = _atan_point_p(a[1] << G) if a[1] != a[0] else a_lo
    return (a_lo[0] >> G, -((-a_hi[1]) >> G))
  def _sin_cos_point_p(x_int_p):
    q = (x_int_p + (HALF_PI_MID_P >> 1)) // HALF_PI_MID_P if x_int_p >= 0 else -((-x_int_p + (HALF_PI_MID_P >> 1)) // HALF_PI_MID_P)
    t = sub((x_int_p, x_int_p), mul_int(HALF_PI_P, q))
    K = 6
    u = shift_out(t, -K)
    assert bmax_abs(u) <= (ONEp >> 5)
    u2 = sqr_p(u)
    cs = (ONEp, ONEp); sn = u; tc = (ONEp, ONEp); ts = u; k = 1
    while True:
      d1 = (2 * k - 1) * (2 * k)
      tc = mul_p(tc, u2)
      tc = (tc[0] // d1, (tc[1] + d1 - 1) // d1)
      d2 = (2 * k) * (2 * k + 1)
      ts = mul_p(ts, u2)
      ts = (ts[0] // d2, (ts[1] + d2 - 1) // d2)
      if k % 2 == 1:
        cs = sub(cs, tc); sn = sub(sn, ts)
      else:
        cs = add(cs, tc); sn = add(sn, ts)
      if bmax_abs(tc) <= 2 and bmax_abs(ts) <= 2:
        cs = (cs[0] - 2, cs[1] + 2)
        sn = (sn[0] - 2, sn[1] + 2); break
      k += 1
    for _ in range(K):
      s2 = shift_out(mul_p(sn, cs), 1)
      c2 = sub(shift_out(sqr_p(cs), 1), (ONEp, ONEp))
      sn = (max(-ONEp, s2[0]), min(ONEp, s2[1]))
      cs = (max(-ONEp, c2[0]), min(ONEp, c2[1]))
    r = q & 3
    if r == 0: return sn, cs
    if r == 1: return cs, neg(sn)
    if r == 2: return neg(sn), neg(cs)
    return neg(cs), sn
  def bsincos(a):
    xm = (a[0] + a[1]) >> 1
    rad = a[1] - xm
    if xm - a[0] > rad: rad = xm - a[0]
    sn_p, cs_p = _sin_cos_point_p(xm << G)
    sn = from_hi(sn_p); cs = from_hi(cs_p)
    return (
      (max(-ONE, sn[0] - rad), min(ONE, sn[1] + rad)),
      (max(-ONE, cs[0] - rad), min(ONE, cs[1] + rad)),
    )
  def bpow_pos(base, exp_iv):
    """Rigorous enclosure of base^exp for base > 0."""
    return bexp(mul(exp_iv, blog(base)))
  def cadd(z, w): return (add(z[0], w[0]), add(z[1], w[1]))
  def csub(z, w): return (sub(z[0], w[0]), sub(z[1], w[1]))
  def cneg(z): return (neg(z[0]), neg(z[1]))
  def cconj(z): return (z[0], neg(z[1]))
  def cmul(z, w):
    return (sub(mul(z[0], w[0]), mul(z[1], w[1])),
        add(mul(z[0], w[1]), mul(z[1], w[0])))
  def cmul_r(z, r): return (mul(z[0], r), mul(z[1], r))
  def cabs_sq(z): return add(sqr(z[0]), sqr(z[1]))
  def cabs(z): return bsqrt(cabs_sq(z))
  def cinv(z):
    d = inv(cabs_sq(z))
    return (mul(z[0], d), mul(neg(z[1]), d))
  def cdiv(z, w): return cmul(z, cinv(w))
  def cexp(z):
    er = bexp(z[0]); si, ci = bsincos(z[1])
    return (mul(er, ci), mul(er, si))
  def clog(z):
    xr, xi = z
    lr = shift_out(blog(cabs_sq(z)), -1)
    if xr[0] > 0:
      ang = batan(div(xi, xr))
    elif xi[0] > 0:
      ang = sub(HALF_PI, batan(div(xr, xi)))
    elif xi[1] < 0:
      ang = sub(neg(HALF_PI), batan(div(xr, xi)))
    else:
      raise ValueError(f"clog branch cut hit: {z}")
    return (lr, ang)
  def csqrt_rhp(z):
    xr, xi = z
    assert xr[0] > 0, f"csqrt_rhp needs Re > 0: {z}"
    r = cabs(z)
    u = bsqrt(shift_out(add(r, xr), -1))
    v = div(xi, shift_out(u, 1))
    return (u, v)
  class Ctx: pass
  c = Ctx()
  c.B = B; c.ONE = ONE; c.PI = PI; c.HALF_PI = HALF_PI; c.LOG2 = LOG2
  c.CBRT4 = CBRT4; c.SQRT3 = SQRT3
  c.add = add; c.sub = sub; c.neg = neg; c.mul = mul; c.mul_int = mul_int; c.div_int_pos = div_int_pos
  c.sqr = sqr; c.inv = inv; c.div = div; c.sqrt = bsqrt; c.shift = shift_out
  c.abs = babs; c.max_abs = bmax_abs; c.from_int = from_int; c.from_rat = from_rat; c.from_dyadic = from_dyadic
  c.exp = bexp; c.log = blog; c.atan = batan; c.sincos = bsincos; c.pow_pos = bpow_pos
  c.cadd = cadd; c.csub = csub; c.cneg = cneg; c.cconj = cconj
  c.cmul = cmul; c.cmul_r = cmul_r; c.cabs_sq = cabs_sq; c.cabs = cabs
  c.cinv = cinv; c.cdiv = cdiv; c.cexp = cexp; c.clog = clog; c.csqrt_rhp = csqrt_rhp
  return c
# 2. DETERMINISTIC DYADIC POLE RECONSTRUCTION & DATA UNPACKING
def make_dyadic_poles(P, S_int, tmax_num, tmax_shift):
  """Exact deterministic dyadic poles (man, shift) with t_j = man / 2^shift > 0."""
  if P == 0:
    return []
  sqP = isqrt(P << 32)
  out = []
  for j in range(P, 0, -1):
    diff = sqP - isqrt(j << 32)
    ef = (S_int * diff) >> 16
    q = ef >> 16; r = ef & 65535
    man = (tmax_num * (((3 << 16) - r) << 28)) // ((3 << 16) + r)
    shift = 28 + tmax_shift + q
    assert man > 0
    out.append((man, shift))
  return out
def unpack_b85(s):
  raw = base64.b85decode("".join(s.split()).encode("ascii"))
  out = []
  i = 0; n = len(raw)
  while i < n:
    ln = raw[i]; i += 1
    out.append(int.from_bytes(raw[i:i + ln], "big", signed=True) if ln else 0)
    i += ln
  return out
# 3. FAST FIXED-POINT INTEGER PRIMITIVES (WITH PROVEN ERROR BOUNDS)
def sincos_fix(x_int, B, HALF_PI_FIX):
  """Compute (sin(x), cos(x)) in units 2^-B for |q| <= 25 (|x| <= 39).
    Proven error <= 2^22 * 2^-B (7 angle doublings from |u| < 2^-7, B <= 640).
    """
  ONE = 1 << B
  q = (x_int + (HALF_PI_FIX >> 1)) // HALF_PI_FIX if x_int >= 0 else -((-x_int + (HALF_PI_FIX >> 1)) // HALF_PI_FIX)
  assert -25 <= q <= 25, f"sincos_fix range exceeded: q={q}"
  t = x_int - q * HALF_PI_FIX
  K = 7
  neg_u = t < 0
  ua = (-t if neg_u else t) >> K
  u2 = (ua * ua) >> B
  cs = ONE; sn = ua; tc = ONE; ts = ua; k = 1
  while True:
    tc = ((tc * u2) >> B) // ((2 * k - 1) * (2 * k))
    ts = ((ts * u2) >> B) // ((2 * k) * (2 * k + 1))
    if k & 1:
      cs -= tc; sn -= ts
    else:
      cs += tc; sn += ts
    if tc == 0 and ts == 0:
      break
    k += 1
  if neg_u:
    sn = -sn
  for _ in range(K):
    s2 = (sn * cs) >> (B - 1)
    c2 = ((cs * cs) >> (B - 1)) - ONE
    sn = s2; cs = c2
  r = q & 3
  if r == 0: return sn, cs
  if r == 1: return cs, -sn
  if r == 2: return -sn, -cs
  return -cs, sn
def exp_fix(x_int, B, LOG2_FIX):
  """Compute exp(x) in units 2^-B for |m| <= 370 (|x| <= 256).
    Proven absolute error <= (2^18 * exp(x) + 1) * 2^-B (8 squarings, B <= 640).
    """
  ONE = 1 << B
  m = (x_int + (LOG2_FIX >> 1)) // LOG2_FIX if x_int >= 0 else -((-x_int + (LOG2_FIX >> 1)) // LOG2_FIX)
  assert -370 <= m <= 370, f"exp_fix range exceeded: m={m}"
  r = x_int - m * LOG2_FIX
  K = 8
  neg_y = r < 0
  ya = (-r if neg_y else r) >> K
  s = ONE; t = ONE; n = 1
  while True:
    t = ((t * ya) >> B) // n
    if t == 0:
      break
    if neg_y and (n & 1):
      s -= t
    else:
      s += t
    n += 1
  for _ in range(K):
    s = (s * s) >> B
  return (s << m) if m >= 0 else (s >> (-m))
def log_fix(x_int, B, LOG2_FIX):
  """Compute log(x) in units 2^-B for x_int > 0, |e| <= 1024.
    Proven absolute error <= 2^15 * 2^-B (B <= 640).
    """
  ONE = 1 << B
  assert x_int > 0
  e = x_int.bit_length() - B
  assert -1024 <= e <= 1024, f"log_fix range exceeded: e={e}"
  v = (x_int << (-e)) if e <= 0 else (x_int >> e)
  for _ in range(3):
    v = isqrt(v << B)
  ya = ((ONE - v) << B) // (v + ONE)
  y2 = (ya * ya) >> B
  s = 0; yp = ya; k = 0
  while True:
    term = yp // (2 * k + 1)
    if term == 0:
      break
    s += term
    yp = (yp * y2) >> B
    k += 1
  return -(s << 4) + e * LOG2_FIX
def goertzel_fix(coeffs, cs, sn, B):
  """Evaluate sum_{k=0}^{d} coeffs[k] * e^{i k s} using real Goertzel recurrence.
    Returns (re, im) in units 2^-B. Proven error <= d*(d+2)*(1 + 2*d*sum|a_k|)*2^-B.
    """
  q = cs << 1
  b1 = 0; b2 = 0
  for k in range(len(coeffs) - 1, 0, -1):
    bk = coeffs[k] + ((q * b1) >> B) - b2
    b2 = b1; b1 = bk
  re = coeffs[0] + ((cs * b1) >> B) - b2
  im = (sn * b1) >> B
  return re, im
def make_pole_band(poles_dy, coeffs_int, Q_C, A_exp, B, L_deg, B_ref=None):
  assert B >= Q_C
  direct = []
  pW = [0] * (L_deg + 1); dpW = [0] * (L_deg + 1)
  pWi = [0] * (L_deg + 1); dpWi = [0] * (L_deg + 1)
  tr = B_ref is not None
  if tr:
    ur = 1 << (B_ref - B); srb = B_ref - B
    epW = [0] * (L_deg + 1); edpW = [0] * (L_deg + 1)
    epWi = [0] * (L_deg + 1); edpWi = [0] * (L_deg + 1)
    sf = 0; sn = 0
  for (man, sh), cr in zip(poles_dy, coeffs_int):
    c = cr << (B - Q_C); psh = sh + A_exp
    if (psh + 6 <= 0) or (man >= (1 << (psh + 6))):
      assert B + psh >= 0
      ip = (1 << (B + psh)) // man; tm = (c * ip) >> B
      pW[1] += tm; dpW[1] += tm
      if tr:
        ca = abs(cr) << (B_ref - Q_C); sf += ca; ih = (ip + 1) << srb
        ta = -((-(ca * ih)) >> B_ref); et = -((-(ca * ur)) >> B_ref) + ur if tm else ta
        epW[1] += et; edpW[1] += et
      for l in range(2, L_deg + 1):
        pt = tm; tm = -((tm * ip) >> B); pW[l] += tm; dpW[l] += l * tm
        if tr:
          if pt == 0: ta = -((-(ta * ih)) >> B_ref); et = ta
          else:
            et = -((-(et * ih)) >> B_ref) + -((-(ta * ur)) >> B_ref) + ur
            ta = -((-(ta * ih)) >> B_ref)
            if tm == 0 and ta < et: et = ta
          epW[l] += et; edpW[l] += l * et
    elif (psh - 6 > 0) and ((man << 6) <= (1 << psh)):
      pf = (man << (B - psh)) if B >= psh else (man >> (psh - B))
      pWi[0] += c; tm = c
      if tr:
        ca = abs(cr) << (B_ref - Q_C); sn += ca; ph = (pf + 1) << srb; ta = ca; et = 0
      for l in range(1, L_deg + 1):
        pt = tm; tm = -((tm * pf) >> B); pWi[l] += tm; dpWi[l] += (-l) * tm
        if tr:
          if pt == 0: ta = -((-(ta * ph)) >> B_ref); et = ta
          else:
            et = -((-(et * ph)) >> B_ref) + -((-(ta * ur)) >> B_ref) + ur
            ta = -((-(ta * ph)) >> B_ref)
            if tm == 0 and ta < et: et = ta
          epWi[l] += et; edpWi[l] += l * et
    else:
      pf = (man << (B - psh)) if B >= psh else (man >> (psh - B))
      direct.append((pf, c))
  return direct, pW, dpW, pWi, dpWi, ((epW, edpW, epWi, edpWi, sf, sn) if tr else 0)
def horner_c_fix(coeffs, wr, wi, B):
  """Evaluate sum_{l=0}^L coeffs[l] * (wr + i*wi)^l (real coeffs, complex arg) at scale 2^-B."""
  rr = 0; ri = 0
  for l in range(len(coeffs) - 1, -1, -1):
    nr = ((rr * wr - ri * wi) >> B) + coeffs[l]
    ni = (rr * wi + ri * wr) >> B
    rr, ri = nr, ni
  return rr, ri
def eval_pole_band_fix(band, wr, wi, B):
  """Evaluate sum c_j * W/(W+p_j) and sum c_j * W*d/dW(...) at W = (wr, wi) (scale 2^-B).
    Requires 1/2 <= |W| <= 2.5. Uses batched Montgomery inversion on direct poles (batches of 8).
    """
  ONE = 1 << B
  ONE2 = 1 << (2 * B)
  direct, poly_W, dpoly_W, poly_Winv, dpoly_Winv, _ = band
  hr, hi = horner_c_fix(poly_W, wr, wi, B)
  dr, di = horner_c_fix(dpoly_W, wr, wi, B)
  w2 = (wr * wr + wi * wi) >> B
  assert (ONE >> 2) <= w2 <= (6 * ONE), f"Banded pole |W|^2 out of [1/4, 6]: {w2 / ONE}"
  inv_w2 = ONE2 // w2
  iwr = (wr * inv_w2) >> B
  iwi = (-wi * inv_w2) >> B
  h2r, h2i = horner_c_fix(poly_Winv, iwr, iwi, B)
  d2r, d2i = horner_c_fix(dpoly_Winv, iwr, iwi, B)
  hr += h2r; hi += h2i; dr += d2r; di += d2i
  wi2 = (wi * wi) >> B
  for p, c in direct:
    dr_j = wr + p
    dj = ((dr_j * dr_j) >> B) + wi2
    inv_d = ONE2 // dj
    qr = (p * (((dr_j * inv_d) >> B))) >> B
    qi = -((p * ((wi * inv_d) >> B)) >> B)
    pr = ONE - qr; pi_ = -qi
    hr += (c * pr) >> B; hi += (c * pi_) >> B
    dpr = (pr * qr - pi_ * qi) >> B
    dpi = (pr * qi + pi_ * qr) >> B
    dr += (c * dpr) >> B; di += (c * dpi) >> B
  return hr, hi, dr, di
def verify_crest_cap(H, s0_iv, mu_ivs, omg_iv, exps_p, poles_p, d_p, c_p_ivs,
          m0, ta_ivs, alphas_osc, alphas_real, cpoles, tpoles, d_a, c_a_ivs,
          A_cut_num, A_cut_den):
  """Rigorous truncated Puiseux certification on s in [0, s0], u = s/2 in [0, u0].
    Every real Puiseux element is (dict[tau -> Box], rem_hi_int) representing
        f(u) = sum_{tau in Gamma} c_tau * u^{alpha(tau)} + r(u),  |r(u)| <= (rem_hi/2^B) * u^{A_cut}.
    Oscillatory adjoint functions use 3 linear channels: ch0 + chc*cos(omg*log(2u)) + chs*sin(omg*log(2u)).
    Returns dict with:
      eps_crest, reH_min, v_min, v_max, th_lo, th_hi, D_max, p_max,
      adj_int_crest (upper bound on 8 * int_0^s0 s^(1/8) |R_adj(s)| ds),
      signed_int_crest (enclosure of -(1/2) * int_0^s0 p(s) J'(s) ds).
    """
  B = H.B; ONE = H.ONE; Z = (0, 0)
  mu1, mu2, mu3 = mu_ivs
  u0 = H.shift(s0_iv, -1)
  u0_hi = (u0[1], u0[1])
  A_cut = H.from_rat(A_cut_num, A_cut_den)
  mu1_lo, mu1_hi = mu1; mu2_lo, mu2_hi = mu2; mu3_lo, mu3_hi = mu3
  Ac_lo = A_cut[0]
  Gamma = []
  alpha_map = {}
  n3 = 0
  while n3 * mu3_lo < Ac_lo:
    n2 = 0
    while n3 * mu3_lo + n2 * mu2_lo < Ac_lo:
      n1 = 0
      while n3 * mu3_lo + n2 * mu2_lo + n1 * mu1_lo < Ac_lo:
        n0 = 0
        while True:
          a_iv = H.add(H.add(H.from_int(n0), H.mul_int(mu1, n1)),
                H.add(H.mul_int(mu2, n2), H.mul_int(mu3, n3)))
          if a_iv[1] >= Ac_lo:
            break
          tau = (n0, n1, n2, n3)
          Gamma.append(tau)
          alpha_map[tau] = a_iv
          n0 += 1
        n1 += 1
      n2 += 1
    n3 += 1
  assert (0, 0, 0, 0) in alpha_map
  for man, sh in poles_p + cpoles:
    t_iv = H.from_dyadic(man, sh)
    assert H.shift(s0_iv, 2)[1] < t_iv[0], f"s0 too large for pole {man}/2^{sh}"
  log_u0 = H.log(u0)
  log_u0_hi = H.log(u0_hi)
  u0_pow = {}
  u0_pow_m18 = {}
  for tau in Gamma:
    a_iv = alpha_map[tau]
    if tau == (0, 0, 0, 0):
      u0_pow[tau] = (ONE, ONE)
    else:
      u0_pow[tau] = H.exp(H.mul(a_iv, log_u0))
      a_m18 = H.sub(a_iv, H.from_rat(1, 8))
      assert a_m18[0] > 0, f"exponent {tau} <= 1/8"
      u0_pow_m18[tau] = H.exp(H.mul(a_m18, log_u0))
  u0_Ac = H.exp(H.mul(A_cut, log_u0))
  u0_Ac_m18 = H.exp(H.mul(H.sub(A_cut, H.from_rat(1, 8)), log_u0))
  m_int = (A_cut_num + A_cut_den - 1) // A_cut_den - 1
  u0_int_slack = H.exp(H.mul(H.sub(H.from_int(m_int + 1), A_cut), log_u0_hi))[1]
  def _up_mul(a_hi, b_hi):
    return -((-(a_hi * b_hi)) >> B)
  _excess_cache = {}
  def u0_excess_hi(tau):
    if tau in _excess_cache:
      return _excess_cache[tau]
    a_iv = H.add(H.add(H.from_int(tau[0]), H.mul_int(mu1, tau[1])),
          H.add(H.mul_int(mu2, tau[2]), H.mul_int(mu3, tau[3])))
    diff = H.sub(a_iv, A_cut)
    assert diff[0] >= 0, f"Exponent {tau} below A_cut"
    val = H.exp(H.mul(diff, log_u0))[1]
    _excess_cache[tau] = val
    return val
  # --- Real Puiseux ring operations ---
  def p_zero():
    return ({}, 0)
  def p_const(iv):
    return ({(0, 0, 0, 0): iv}, 0) if (iv[0] != 0 or iv[1] != 0) else ({}, 0)
  def p_add(a, b):
    d = dict(a[0])
    for k, v in b[0].items():
      d[k] = H.add(d[k], v) if k in d else v
    return (d, a[1] + b[1])
  def p_sub(a, b):
    d = dict(a[0])
    for k, v in b[0].items():
      d[k] = H.sub(d[k], v) if k in d else H.neg(v)
    return (d, a[1] + b[1])
  def p_scale(a, iv):
    s_abs = H.max_abs(iv)
    d = {k: H.mul(v, iv) for k, v in a[0].items()}
    return (d, _up_mul(a[1], s_abs))
  def p_bound_poly(a):
    """Upper bound (int at scale 2^B) on |sum c_tau u^tau| over [0, u0]."""
    tot = 0
    for k, v in a[0].items():
      tot += _up_mul(H.max_abs(v), u0_pow[k][1])
    return tot
  def p_bound_abs(a):
    """Upper bound (int at scale 2^B) on |f(u)| over [0, u0]."""
    return p_bound_poly(a) + _up_mul(a[1], u0_Ac[1])
  def p_enclose(a):
    """Box enclosing f(u) for all u in [0, u0]."""
    c0 = a[0].get((0, 0, 0, 0), Z)
    rad = _up_mul(a[1], u0_Ac[1])
    for k, v in a[0].items():
      if k != (0, 0, 0, 0):
        rad += _up_mul(H.max_abs(v), u0_pow[k][1])
    return (c0[0] - rad, c0[1] + rad)
  def p_mul(a, b):
    da, ra = a; db, rb = b
    out = {}
    rem = 0
    for ka, va in da.items():
      for kb, vb in db.items():
        k = (ka[0] + kb[0], ka[1] + kb[1], ka[2] + kb[2], ka[3] + kb[3])
        prod = H.mul(va, vb)
        if k in alpha_map:
          out[k] = H.add(out[k], prod) if k in out else prod
        else:
          rem += _up_mul(H.max_abs(prod), u0_excess_hi(k))
    if ra or rb:
      ma = p_bound_poly(a); mb = p_bound_poly(b)
      rem += _up_mul(ma, rb) + _up_mul(mb, ra) + _up_mul(_up_mul(ra, rb), u0_Ac[1])
    return (out, rem)
  def cp_zero(): return (p_zero(), p_zero())
  def cp_add(a, b): return (p_add(a[0], b[0]), p_add(a[1], b[1]))
  def cp_sub(a, b): return (p_sub(a[0], b[0]), p_sub(a[1], b[1]))
  def cp_conj(a): return (a[0], ( {k: H.neg(v) for k, v in a[1][0].items()}, a[1][1] ))
  def cp_scale_r(a, iv): return (p_scale(a[0], iv), p_scale(a[1], iv))
  def cp_scale_c(a, z_iv):
    return (p_sub(p_scale(a[0], z_iv[0]), p_scale(a[1], z_iv[1])),
        p_add(p_scale(a[0], z_iv[1]), p_scale(a[1], z_iv[0])))
  def cp_mul(a, b):
    return (p_sub(p_mul(a[0], b[0]), p_mul(a[1], b[1])),
        p_add(p_mul(a[0], b[1]), p_mul(a[1], b[0])))
  def p_shift_exp(a, tau_sh):
    """Multiply Puiseux element by u^{alpha(tau_sh)}."""
    out = {}; rem = 0
    for k, v in a[0].items():
      kn = (k[0] + tau_sh[0], k[1] + tau_sh[1], k[2] + tau_sh[2], k[3] + tau_sh[3])
      if kn in alpha_map:
        out[kn] = v
      else:
        rem += _up_mul(H.max_abs(v), u0_excess_hi(kn))
    if a[1]:
      rem += _up_mul(a[1], u0_pow[tau_sh][1] if tau_sh in u0_pow else u0_excess_hi(tau_sh))
    return (out, rem)
  def p_inv_1p(delta):
    assert (0, 0, 0, 0) not in delta[0]
    eta = p_bound_abs(delta)
    assert eta < (ONE >> 2), f"p_inv_1p delta too large: {eta / ONE}"
    L = int(A_cut_num / (0.75 * A_cut_den)) + 2
    res = p_const((ONE, ONE))
    dpow = p_const((ONE, ONE))
    for k in range(1, L + 1):
      dpow = p_mul(dpow, delta)
      res = p_sub(res, dpow) if (k & 1) else p_add(res, dpow)
    dpow_next = p_mul(dpow, delta)
    assert not dpow_next[0], f"p_inv_1p L={L} too small"
    inv_1m = H.inv(H.sub((ONE, ONE), (0, eta)))[1]
    return (res[0], res[1] + _up_mul(dpow_next[1], inv_1m))
  def p_binom_1p(delta, p_num, p_den):
    """Exact Puiseux for (1 + delta)^(p_num/p_den) for |delta| <= eta < 1/4."""
    assert (0, 0, 0, 0) not in delta[0]
    eta = p_bound_abs(delta)
    assert eta < (ONE >> 2)
    L = int(A_cut_num / (0.75 * A_cut_den)) + 2
    res = p_const((ONE, ONE))
    dpow = p_const((ONE, ONE))
    binom = (ONE, ONE)
    for k in range(1, L + 1):
      binom = H.mul(binom, H.from_rat(p_num - (k - 1) * p_den, k * p_den))
      dpow = p_mul(dpow, delta)
      res = p_add(res, p_scale(dpow, binom))
    b_next = H.mul(binom, H.from_rat(p_num - L * p_den, (L + 1) * p_den))
    dpow_next = p_mul(dpow, delta)
    assert not dpow_next[0], f"p_binom_1p L={L} too small"
    inv_1m = H.inv(H.sub((ONE, ONE), (0, eta)))[1]
    fac = ONE
    for _ in range(L + 2):
      fac = _up_mul(fac, inv_1m)
    rem_add = _up_mul(_up_mul(H.max_abs(b_next), fac), dpow_next[1])
    return (res[0], res[1] + rem_add)
  # --- Elementary integer-power Puiseux series in u in [0, u0] ---
  def taylor_exp_ic(c_iv):
    """Complex Puiseux for exp(i * c * u) up to u^{m_int}."""
    re_d = {}; im_d = {}
    cpow = (ONE, ONE); fact = 1
    for k in range(m_int + 1):
      term = H.div_int_pos(cpow, fact)
      r = k & 3
      if r == 0: re_d[(k, 0, 0, 0)] = term
      elif r == 1: im_d[(k, 0, 0, 0)] = term
      elif r == 2: re_d[(k, 0, 0, 0)] = H.neg(term)
      else: im_d[(k, 0, 0, 0)] = H.neg(term)
      cpow = H.mul(cpow, c_iv); fact *= (k + 1)
    rem = _up_mul(H.div_int_pos((0, H.max_abs(cpow)), fact)[1], u0_int_slack)
    return ((re_d, rem), (im_d, rem))
  def taylor_sin_u():
    d = {}; fact = 1
    for k in range(1, m_int + 1):
      fact *= k
      if k & 1:
        iv = H.from_rat(1 if ((k - 1) // 2) % 2 == 0 else -1, fact)
        d[(k, 0, 0, 0)] = iv
    fact *= (m_int + 1)
    rem = _up_mul(H.from_rat(1, fact)[1], u0_int_slack)
    return (d, rem)
  def taylor_cos_u():
    d = {}; fact = 1
    for k in range(m_int + 1):
      if k > 0: fact *= k
      if k % 2 == 0:
        iv = H.from_rat(1 if (k // 2) % 2 == 0 else -1, fact)
        d[(k, 0, 0, 0)] = iv
    fact *= (m_int + 1)
    rem = _up_mul(H.from_rat(1, fact)[1], u0_int_slack)
    return (d, rem)
  def taylor_sinc_u():
    """sinc(u) = sin(u)/u = sum (-1)^m u^(2m) / (2m+1)!"""
    d = {}; fact = 1
    for k in range(m_int + 1):
      fact *= (k + 1)
      if k % 2 == 0:
        iv = H.from_rat(1 if (k // 2) % 2 == 0 else -1, fact)
        d[(k, 0, 0, 0)] = iv
    fact *= (m_int + 2)
    rem = _up_mul(H.from_rat(1, fact)[1], u0_int_slack)
    return (d, rem)
  def taylor_log_sinc_u():
    """log(sinc(u)) = log(1 - delta_sinc) where delta_sinc = 1 - sinc(u) = O(u^2)."""
    sinc_p = taylor_sinc_u()
    ds = p_sub(p_const((ONE, ONE)), sinc_p)
    ds[0].pop((0, 0, 0, 0), None)
    eta = p_bound_abs(ds)
    assert eta < (ONE >> 4)
    L_ls = (m_int // 2) + 1
    res = p_zero(); dpow = p_const((ONE, ONE))
    for k in range(1, L_ls + 1):
      dpow = p_mul(dpow, ds)
      res = p_sub(res, p_scale(dpow, H.from_rat(1, k)))
    dpow_n = p_mul(dpow, ds)
    assert not dpow_n[0]
    inv_1m = H.inv(H.sub((ONE, ONE), (0, eta)))[1]
    return (res[0], res[1] + _up_mul(dpow_n[1], inv_1m))
  sin_u = taylor_sin_u()
  cos_u = taylor_cos_u()
  sinc_u = taylor_sinc_u()
  log_sinc_u = taylor_log_sinc_u()
  e_iu = taylor_exp_ic((ONE, ONE))
  e_2iu = taylor_exp_ic(H.from_int(2))
  w_cp = (p_scale(p_mul(sin_u, sin_u), H.from_int(2)),
      p_scale(p_mul(sin_u, cos_u), H.from_int(-2)))
  w_pows = [cp_zero()] * (m_int + 1)
  w_pows[0] = (p_const((ONE, ONE)), p_zero())
  for m in range(1, m_int + 1):
    w_pows[m] = cp_mul(w_pows[m - 1], w_cp)
  def cexp_of_small_cp(z_cp):
    """Complex Puiseux exp(z_cp) where z_cp = O(u^2) (no constant or u^1 term)."""
    assert (0, 0, 0, 0) not in z_cp[0][0] and (0, 0, 0, 0) not in z_cp[1][0]
    eta = p_bound_abs(z_cp[0]) + p_bound_abs(z_cp[1])
    assert eta < (ONE >> 3)
    L_e = (m_int // 2) + 2
    res = (p_const((ONE, ONE)), p_zero())
    zp = res
    fact = 1
    for k in range(1, L_e + 1):
      fact *= k
      zp = cp_mul(zp, z_cp)
      res = cp_add(res, cp_scale_r(zp, H.from_rat(1, fact)))
    zp_n = cp_mul(zp, z_cp)
    assert not zp_n[0][0] and not zp_n[1][0]
    fac_rem = H.from_rat(2, fact * (L_e + 1))[1]
    r_add = _up_mul(fac_rem, zp_n[0][1] + zp_n[1][1])
    return ((res[0][0], res[0][1] + r_add), (res[1][0], res[1][1] + r_add))
  def build_w_alpha(tau):
    """Exact complex Puiseux for w^{alpha(tau)} = (2u)^a * e^{-i*pi*a/2} * sinc(u)^a * e^{i*a*u}."""
    a_iv = alpha_map[tau]
    ls_a = (p_scale(log_sinc_u, a_iv), p_zero())
    sinc_a = cexp_of_small_cp(ls_a)
    e_iau = taylor_exp_ic(a_iv)
    prod = cp_mul(sinc_a, e_iau)
    two_a = H.exp(H.mul(a_iv, H.LOG2))
    s_ph, c_ph = H.sincos(H.neg(H.mul(H.HALF_PI, a_iv)))
    pref = (H.mul(two_a, c_ph), H.mul(two_a, s_ph))
    prod = cp_scale_c(prod, pref)
    return (p_shift_exp(prod[0], tau), p_shift_exp(prod[1], tau))
  # --- Build primal Delta_H = H - 1 and D = e^{iu} w H_w on [0, u0] ---
  dH_cp = cp_zero()
  D_cp = cp_zero()
  col = 0
  for tau in exps_p:
    cj = c_p_ivs[col]; col += 1
    wa = build_w_alpha(tau)
    dH_cp = cp_add(dH_cp, cp_scale_r(wa, cj))
    a_iv = alpha_map[tau]
    D_cp = cp_add(D_cp, cp_scale_r(cp_mul(e_iu, wa), H.mul(cj, a_iv)))
  pole_Sm = [Z] * (m_int + 1)
  pole_dSm = [Z] * (m_int + 1)
  pole_rem_H = 0; pole_rem_D = 0
  for (man, sh) in poles_p:
    cj = c_p_ivs[col]; col += 1
    inv_t = H.inv(H.from_dyadic(man, sh))
    tp = inv_t
    for m in range(1, m_int + 1):
      term = H.mul(cj, tp)
      if (m & 1) == 0:
        term = H.neg(term)
      pole_Sm[m] = H.add(pole_Sm[m], term)
      pole_dSm[m] = H.add(pole_dSm[m], H.mul_int(term, m))
      tp = H.mul(tp, inv_t)
    r_base = _up_mul(_up_mul(H.max_abs(cj), H.shift((0, tp[1]), m_int + 1)[1]), u0_int_slack)
    pole_rem_H += r_base
    pole_rem_D += (2 * m_int + 1) * r_base
  for m in range(1, m_int + 1):
    dH_cp = cp_add(dH_cp, cp_scale_r(w_pows[m], pole_Sm[m]))
    D_cp = cp_add(D_cp, cp_scale_r(cp_mul(e_iu, w_pows[m]), pole_dSm[m]))
  dH_cp = ((dH_cp[0][0], dH_cp[0][1] + pole_rem_H), (dH_cp[1][0], dH_cp[1][1] + pole_rem_H))
  D_cp = ((D_cp[0][0], D_cp[0][1] + pole_rem_D), (D_cp[1][0], D_cp[1][1] + pole_rem_D))
  # 1 - e^{2 i k u} = -sum_{m=1}^{m_int} (2 i k u)^m / m! + rem
  f_S = [Z] * (m_int + 1)
  f_dS = [Z] * (m_int + 1) # sum d_k * k^(m+1)
  f_rem_H = 0; f_rem_D = 0
  fact_mp1 = 1
  for m in range(1, m_int + 2): fact_mp1 *= m
  fact_m = fact_mp1 // (m_int + 1)
  inv_fmp1 = H.from_rat(1, fact_mp1)[1]
  inv_fm = H.from_rat(1, fact_m)[1]
  for k in range(1, d_p + 1):
    dk = c_p_ivs[col]; col += 1
    kp = 1
    for m in range(m_int + 1):
      f_S[m] = H.add(f_S[m], H.mul_int(dk, kp))
      kp *= k
      f_dS[m] = H.add(f_dS[m], H.mul_int(dk, kp))
    r_h = _up_mul(_up_mul(H.max_abs(dk), ((2 * k) ** (m_int + 1)) * inv_fmp1), u0_int_slack)
    r_d = _up_mul(_up_mul(H.max_abs(dk), 2 * k * ((2 * k) ** m_int) * inv_fm), u0_int_slack)
    f_rem_H += r_h; f_rem_D += r_d
  fh_re = {}; fh_im = {}
  fact = 1; p2 = 1
  for m in range(1, m_int + 1):
    fact *= m; p2 *= 2
    coef = H.div_int_pos(H.mul_int(f_S[m], p2), fact)
    r = m & 3
    if r == 0: fh_re[(m, 0, 0, 0)] = H.neg(coef)
    elif r == 1: fh_im[(m, 0, 0, 0)] = H.neg(coef)
    elif r == 2: fh_re[(m, 0, 0, 0)] = coef
    else: fh_im[(m, 0, 0, 0)] = coef
  dH_cp = cp_add(dH_cp, ((fh_re, f_rem_H), (fh_im, f_rem_H)))
  fd_re = {}; fd_im = {}
  fact = 1; p2 = 1
  for m in range(m_int):
    if m > 0: fact *= m; p2 *= 2
    coef = H.div_int_pos(H.mul_int(f_dS[m], p2), fact)
    r = m & 3
    if r == 0: fd_re[(m, 0, 0, 0)] = coef
    elif r == 1: fd_im[(m, 0, 0, 0)] = coef
    elif r == 2: fd_re[(m, 0, 0, 0)] = H.neg(coef)
    else: fd_im[(m, 0, 0, 0)] = H.neg(coef)
  neg2i_sin = (p_zero(), p_scale(sin_u, H.from_int(-2)))
  D_fourier = cp_mul(neg2i_sin, ((fd_re, 0), (fd_im, 0)))
  D_cp = cp_add(D_cp, ((D_fourier[0][0], D_fourier[0][1] + f_rem_D),
            (D_fourier[1][0], D_fourier[1][1] + f_rem_D)))
  assert (0, 0, 0, 0) not in dH_cp[0][0] and (0, 0, 0, 0) not in dH_cp[1][0]
  assert (0, 0, 0, 0) not in D_cp[0][0] and (0, 0, 0, 0) not in D_cp[1][0]
  # --- Primal residual R(2u) with exact algebraic cancellation of constant term 1 - 2*(1/2) = 0 ---
  H_cp = cp_add((p_const((ONE, ONE)), p_zero()), dH_cp)
  Hc_cp = cp_conj(H_cp)
  dV2 = p_add(p_scale(dH_cp[0], H.from_int(2)), p_add(p_mul(dH_cp[0], dH_cp[0]), p_mul(dH_cp[1], dH_cp[1])))
  assert (0, 0, 0, 0) not in dV2[0]
  V2 = p_add(p_const((ONE, ONE)), dV2)
  dcos_u = p_sub(cos_u, p_const((ONE, ONE)))
  dcos_u[0].pop((0, 0, 0, 0), None)
  V4 = p_mul(V2, V2)
  term1_m1 = p_add(p_mul(dcos_u, V4), p_add(p_scale(dV2, H.from_int(2)), p_mul(dV2, dV2)))
  # 3*V^2 * Re(D * conj(H))
  re_DHc = p_add(p_mul(D_cp[0], H_cp[0]), p_mul(D_cp[1], H_cp[1]))
  term2 = p_scale(p_mul(V2, re_DHc), H.from_int(3))
  e_m_iu3 = taylor_exp_ic(H.from_rat(-1, 3))
  dE_cp = cp_sub(e_m_iu3, (p_const((ONE, ONE)), p_zero()))
  dE_cp[0][0].pop((0, 0, 0, 0), None); dE_cp[1][0].pop((0, 0, 0, 0), None)
  dHc_cp = cp_conj(dH_cp)
  dProd = cp_add(cp_add(dE_cp, dHc_cp), cp_mul(dE_cp, dHc_cp))
  im_t3 = p_add(p_scale(dProd[1], H.shift(H.SQRT3, -1)), p_scale(dProd[0], H.from_rat(1, 2)))
  R_p = p_sub(p_add(term1_m1, term2), p_scale(im_t3, H.from_int(2)))
  assert (0, 0, 0, 0) not in R_p[0], "R_p must have zero constant term!"
  inv_2_18 = H.exp(H.mul(H.from_rat(-1, 8), H.LOG2))[1]
  eps_u = _up_mul(R_p[1], u0_Ac_m18[1])
  for k, v in R_p[0].items():
    eps_u += _up_mul(H.max_abs(v), u0_pow_m18[k][1])
  eps_crest = _up_mul(eps_u, inv_2_18)
  reH_iv = p_enclose(H_cp[0])
  imH_iv = p_enclose(H_cp[1])
  assert reH_iv[0] > (ONE >> 1), f"Crest Re(H) too small: {reH_iv}"
  V_iv = H.sqrt(p_enclose(V2))
  D_max = p_bound_abs(D_cp[0]) + p_bound_abs(D_cp[1])
  argH_rad = H.div((0, H.max_abs(imH_iv)), (reH_iv[0], reH_iv[0]))[1]
  pi6 = H.div_int_pos(H.PI, 6)
  s0_6 = H.div_int_pos(s0_iv, 6)
  th_lo = pi6[0] - s0_6[1] - argH_rad
  th_hi = pi6[1] + argH_rad
  assert th_lo > 0 and th_hi < ONE
  # --- Primal derived Puiseux quantities for adjoint ---
  V_inv = p_binom_1p(dV2, -1, 2)
  V_p = p_binom_1p(dV2, 1, 2)
  V3 = p_mul(V2, V_p)
  Jp_p = p_mul(R_p, V_inv)
  epi6 = (H.shift(H.SQRT3, -1), H.from_rat(1, 2))
  et0_cp = cp_scale_c(e_m_iu3, epi6)
  et0_Hc = cp_mul(et0_cp, Hc_cp)
  C_p = p_mul(et0_Hc[0], V_inv)
  S_p = p_mul(et0_Hc[1], V_inv)
  inv_c0 = H.inv(H.shift(H.SQRT3, -1))
  dC_p = p_sub(p_scale(C_p, inv_c0), p_const((ONE, ONE)))
  c0_err = dC_p[0].pop((0, 0, 0, 0), Z)
  c_lead = C_p[0][(0, 0, 0, 0)]
  inv_clead = H.inv(c_lead)
  dC_p = p_scale(C_p, inv_clead)
  dC_p[0].pop((0, 0, 0, 0), None)
  C_inv = p_scale(p_inv_1p(dC_p), inv_clead)
  V2_inv = p_inv_1p(dV2)
  im_DHc = p_sub(p_mul(D_cp[1], H_cp[0]), p_mul(D_cp[0], H_cp[1]))
  im_D_over_H = p_mul(im_DHc, V2_inv)
  I0_Cp = p_add(
    p_scale(p_mul(p_mul(sin_u, V3), S_p), H.from_rat(1, 6)),
    p_scale(p_mul(p_mul(V3, S_p), im_D_over_H), H.from_rat(1, 2)),
  )
  # --- 3-Channel Puiseux for Adjoint F_H and sin(u)*z*F_H'(z) ---
  def r3_zero(): return (p_zero(), p_zero(), p_zero())
  def r3_add(a, b): return (p_add(a[0], b[0]), p_add(a[1], b[1]), p_add(a[2], b[2]))
  def r3_sub(a, b): return (p_sub(a[0], b[0]), p_sub(a[1], b[1]), p_sub(a[2], b[2]))
  def r3_mul_p0(a, p0): return (p_mul(a[0], p0), p_mul(a[1], p0), p_mul(a[2], p0))
  def r3_scale(a, iv): return (p_scale(a[0], iv), p_scale(a[1], iv), p_scale(a[2], iv))
  F_re3 = r3_zero(); F_im3 = r3_zero()
  G_re3 = r3_zero(); G_im3 = r3_zero()
  wh_cp = cp_scale_r(w_cp, H.from_rat(1, 2))
  log_1pz = (p_const(H.LOG2), p_zero())
  wh_pow = (p_const((ONE, ONE)), p_zero())
  for k in range(1, m_int + 1):
    wh_pow = cp_mul(wh_pow, wh_cp)
    log_1pz = cp_sub(log_1pz, cp_scale_r(wh_pow, H.from_rat(1, k)))
  wh_rem = _up_mul(H.from_rat(2, m_int + 1)[1], u0_int_slack)
  log_1pz = ((log_1pz[0][0], log_1pz[0][1] + wh_rem), (log_1pz[1][0], log_1pz[1][1] + wh_rem))
  zp1_cp = cp_sub((p_const(H.from_int(2)), p_zero()), w_cp)
  inv_1pz = (p_const((ONE, ONE)), p_zero())
  wh_pow = (p_const((ONE, ONE)), p_zero())
  for k in range(1, m_int + 1):
    wh_pow = cp_mul(wh_pow, wh_cp)
    inv_1pz = cp_add(inv_1pz, wh_pow)
  inv_1pz = cp_scale_r(inv_1pz, H.from_rat(1, 2))
  inv_1pz = ((inv_1pz[0][0], inv_1pz[0][1] + u0_int_slack), (inv_1pz[1][0], inv_1pz[1][1] + u0_int_slack))
  Gm_cp = (p_const(ta_ivs[0]), p_zero())
  zGmp_cp = cp_zero()
  zp1_pow = (p_const((ONE, ONE)), p_zero())
  for m in range(1, m0 + 1):
    zGmp_cp = cp_add(zGmp_cp, cp_scale_r(cp_mul(e_2iu, zp1_pow), H.mul_int(ta_ivs[m], m)))
    zp1_pow = cp_mul(zp1_pow, zp1_cp)
    Gm_cp = cp_add(Gm_cp, cp_scale_r(zp1_pow, ta_ivs[m]))
  Fs_cp = cp_mul(Gm_cp, log_1pz)
  zFsp_cp = cp_add(cp_mul(zGmp_cp, log_1pz), cp_mul(cp_mul(Gm_cp, e_2iu), inv_1pz))
  szFsp_cp = (p_mul(sin_u, zFsp_cp[0]), p_mul(sin_u, zFsp_cp[1]))
  F_re3 = (p_add(F_re3[0], Fs_cp[0]), F_re3[1], F_re3[2])
  F_im3 = (p_add(F_im3[0], Fs_cp[1]), F_im3[1], F_im3[2])
  G_re3 = (p_add(G_re3[0], szFsp_cp[0]), G_re3[1], G_re3[2])
  G_im3 = (p_add(G_im3[0], szFsp_cp[1]), G_im3[1], G_im3[2])
  # 2. Oscillatory crest powers w^{a +- i*omg}
  e_pos_piw2 = H.exp(H.mul(H.HALF_PI, omg_iv))
  e_neg_piw2 = H.inv(e_pos_piw2)
  def taylor_exp_real(c_iv):
    d = {}; cpow = (ONE, ONE); fact = 1
    for k in range(m_int + 1):
      d[(k, 0, 0, 0)] = H.div_int_pos(cpow, fact)
      cpow = H.mul(cpow, c_iv); fact *= (k + 1)
    rem = _up_mul(H.div_int_pos((0, 2 * H.max_abs(cpow)), fact)[1], u0_int_slack)
    return (d, rem)
  e_neg_omgu = taylor_exp_real(H.neg(omg_iv))
  e_pos_omgu = taylor_exp_real(omg_iv)
  neg_ihalf_eiu = (p_scale(e_iu[1], H.from_rat(1, 2)), p_scale(e_iu[0], H.from_rat(-1, 2))) # (-i/2)*e^{iu} = (sin(u)/2, -cos(u)/2)
  col_a = 0
  for tau in alphas_osc:
    c_cos = c_a_ivs[col_a]; c_sin = c_a_ivs[col_a + 1]; col_a += 2
    a_iv = alpha_map[tau]
    two_a = H.exp(H.mul(a_iv, H.LOG2)) if tau != (0, 0, 0, 0) else (ONE, ONE)
    s_ph, c_ph = H.sincos(H.neg(H.mul(H.HALF_PI, a_iv)))
    e_iau = taylor_exp_ic(a_iv)
    sinc_p = cexp_of_small_cp((p_scale(log_sinc_u, a_iv), p_scale(log_sinc_u, omg_iv)))
    sinc_m = cexp_of_small_cp((p_scale(log_sinc_u, a_iv), p_scale(log_sinc_u, H.neg(omg_iv))))
    Ap = cp_mul(sinc_p, (p_mul(e_iau[0], e_neg_omgu), p_mul(e_iau[1], e_neg_omgu)))
    Am = cp_mul(sinc_m, (p_mul(e_iau[0], e_pos_omgu), p_mul(e_iau[1], e_pos_omgu)))
    pref_p = (H.mul(H.mul(two_a, e_pos_piw2), c_ph), H.mul(H.mul(two_a, e_pos_piw2), s_ph))
    pref_m = (H.mul(H.mul(two_a, e_neg_piw2), c_ph), H.mul(H.mul(two_a, e_neg_piw2), s_ph))
    Ap = cp_scale_c(Ap, pref_p); Am = cp_scale_c(Am, pref_m)
    if tau != (0, 0, 0, 0):
      Ap = (p_shift_exp(Ap[0], tau), p_shift_exp(Ap[1], tau))
      Am = (p_shift_exp(Am[0], tau), p_shift_exp(Am[1], tau))
    Ssum = cp_scale_r(cp_add(Ap, Am), H.from_rat(1, 2))
    Adif = cp_scale_r(cp_sub(Ap, Am), H.from_rat(1, 2))
    iAdif = (p_scale(Adif[1], H.from_int(-1)), Adif[0])
    diviAdif = (Adif[1], p_scale(Adif[0], H.from_int(-1)))
    F_re3 = (p_sub(F_re3[0], p_const(c_cos)),
        p_add(F_re3[1], p_add(p_scale(Ssum[0], c_cos), p_scale(diviAdif[0], c_sin))),
        p_add(F_re3[2], p_add(p_scale(iAdif[0], c_cos), p_scale(Ssum[0], c_sin))))
    F_im3 = (F_im3[0],
        p_add(F_im3[1], p_add(p_scale(Ssum[1], c_cos), p_scale(diviAdif[1], c_sin))),
        p_add(F_im3[2], p_add(p_scale(iAdif[1], c_cos), p_scale(Ssum[1], c_sin))))
    Dp = cp_mul(neg_ihalf_eiu, cp_scale_c(Ap, (a_iv, omg_iv)))
    Dm = cp_mul(neg_ihalf_eiu, cp_scale_c(Am, (a_iv, H.neg(omg_iv))))
    DSsum = cp_scale_r(cp_add(Dp, Dm), H.from_rat(1, 2))
    Ddif = cp_scale_r(cp_sub(Dp, Dm), H.from_rat(1, 2))
    iDdif = (p_scale(Ddif[1], H.from_int(-1)), Ddif[0])
    diviDdif = (Ddif[1], p_scale(Ddif[0], H.from_int(-1)))
    G_re3 = (G_re3[0],
        p_add(G_re3[1], p_add(p_scale(DSsum[0], c_cos), p_scale(diviDdif[0], c_sin))),
        p_add(G_re3[2], p_add(p_scale(iDdif[0], c_cos), p_scale(DSsum[0], c_sin))))
    G_im3 = (G_im3[0],
        p_add(G_im3[1], p_add(p_scale(DSsum[1], c_cos), p_scale(diviDdif[1], c_sin))),
        p_add(G_im3[2], p_add(p_scale(iDdif[1], c_cos), p_scale(DSsum[1], c_sin))))
  # 3. Real crest powers w^a - 1
  for tau in alphas_real:
    cj = c_a_ivs[col_a]; col_a += 1
    wa = build_w_alpha(tau)
    a_iv = alpha_map[tau]
    F_re3 = (p_add(F_re3[0], p_sub(p_scale(wa[0], cj), p_const(cj))), F_re3[1], F_re3[2])
    F_im3 = (p_add(F_im3[0], p_scale(wa[1], cj)), F_im3[1], F_im3[2])
    dg = cp_scale_r(cp_mul(neg_ihalf_eiu, wa), H.mul(cj, a_iv))
    G_re3 = (p_add(G_re3[0], dg[0]), G_re3[1], G_re3[2])
    G_im3 = (p_add(G_im3[0], dg[1]), G_im3[1], G_im3[2])
  # 4. Crest poles w/(w+t) - 1/(1+t), deriv (-i/2)*e^{iu}*phi*(1-phi)
  cp_c0 = Z; cp_Sm = [Z] * (m_int + 1); cp_dSm = [Z] * (m_int + 1)
  cp_rem_F = 0; cp_rem_G = 0
  for (man, sh) in cpoles:
    cj = c_a_ivs[col_a]; col_a += 1
    t_iv = H.from_dyadic(man, sh)
    cp_c0 = H.sub(cp_c0, H.div(cj, H.add((ONE, ONE), t_iv)))
    inv_t = H.inv(t_iv); tp = inv_t
    for m in range(1, m_int + 1):
      term = H.mul(cj, tp)
      if (m & 1) == 0: term = H.neg(term)
      cp_Sm[m] = H.add(cp_Sm[m], term)
      cp_dSm[m] = H.add(cp_dSm[m], H.mul_int(term, m))
      tp = H.mul(tp, inv_t)
    rb = _up_mul(_up_mul(H.max_abs(cj), H.shift((0, tp[1]), m_int + 1)[1]), u0_int_slack)
    cp_rem_F += rb; cp_rem_G += (m_int + 1) * rb
  F_re3 = (p_add(F_re3[0], p_const(cp_c0)), F_re3[1], F_re3[2])
  for m in range(1, m_int + 1):
    wf = cp_scale_r(w_pows[m], cp_Sm[m])
    F_re3 = (p_add(F_re3[0], wf[0]), F_re3[1], F_re3[2])
    F_im3 = (p_add(F_im3[0], wf[1]), F_im3[1], F_im3[2])
    wg = cp_scale_r(cp_mul(neg_ihalf_eiu, w_pows[m]), cp_dSm[m])
    G_re3 = (p_add(G_re3[0], wg[0]), G_re3[1], G_re3[2])
    G_im3 = (p_add(G_im3[0], wg[1]), G_im3[1], G_im3[2])
  F_re3 = ((F_re3[0][0], F_re3[0][1] + cp_rem_F), F_re3[1], F_re3[2])
  F_im3 = ((F_im3[0][0], F_im3[0][1] + cp_rem_F), F_im3[1], F_im3[2])
  G_re3 = ((G_re3[0][0], G_re3[0][1] + cp_rem_G), G_re3[1], G_re3[2])
  G_im3 = ((G_im3[0][0], G_im3[0][1] + cp_rem_G), G_im3[1], G_im3[2])
  tp_c0 = Z; tp_Sm = [Z] * (m_int + 1); tp_dSm = [Z] * (m_int + 1)
  tp_rem_F = 0; tp_rem_G = 0
  for (man, sh) in tpoles:
    cj = c_a_ivs[col_a]; col_a += 1
    tau_iv = H.from_dyadic(man, sh)
    a_t = H.add(H.from_int(2), tau_iv)
    inv_a = H.inv(a_t)
    c0_j = H.sub(H.div(H.from_int(2), a_t), H.inv(H.add((ONE, ONE), tau_iv)))
    tp_c0 = H.add(tp_c0, H.mul(cj, c0_j))
    pref_f = H.neg(H.mul(cj, H.mul(tau_iv, inv_a)))
    pref_g = H.mul(cj, H.mul(tau_iv, H.sqr(inv_a)))
    ap = (ONE, ONE)
    for m in range(m_int + 1):
      if m >= 1:
        tp_Sm[m] = H.add(tp_Sm[m], H.mul(pref_f, ap))
      tp_dSm[m] = H.add(tp_dSm[m], H.mul_int(H.mul(pref_g, ap), m + 1))
      ap = H.mul(ap, inv_a)
    tp_rem_F += _up_mul(2 * H.max_abs(cj), u0_int_slack)
    tp_rem_G += _up_mul(2 * (m_int + 2) * H.max_abs(cj), u0_int_slack)
  F_re3 = (p_add(F_re3[0], p_const(tp_c0)), F_re3[1], F_re3[2])
  tp_g_poly = cp_zero()
  for m in range(m_int + 1):
    if m >= 1:
      wf = cp_scale_r(w_pows[m], tp_Sm[m])
      F_re3 = (p_add(F_re3[0], wf[0]), F_re3[1], F_re3[2])
      F_im3 = (p_add(F_im3[0], wf[1]), F_im3[1], F_im3[2])
    tp_g_poly = cp_add(tp_g_poly, cp_scale_r(w_pows[m], tp_dSm[m]))
  tp_g_full = cp_mul(e_2iu, tp_g_poly)
  G_re3 = (p_add(G_re3[0], p_mul(sin_u, tp_g_full[0])), G_re3[1], G_re3[2])
  G_im3 = (p_add(G_im3[0], p_mul(sin_u, tp_g_full[1])), G_im3[1], G_im3[2])
  F_re3 = ((F_re3[0][0], F_re3[0][1] + tp_rem_F), F_re3[1], F_re3[2])
  F_im3 = ((F_im3[0][0], F_im3[0][1] + tp_rem_F), F_im3[1], F_im3[2])
  G_re3 = ((G_re3[0][0], G_re3[0][1] + tp_rem_G), G_re3[1], G_re3[2])
  G_im3 = ((G_im3[0][0], G_im3[0][1] + tp_rem_G), G_im3[1], G_im3[2])
  af_S = [Z] * (m_int + 1); af_dS = [Z] * (m_int + 1)
  af_rem_F = 0; af_rem_G = 0
  for k in range(1, d_a + 1):
    bk = c_a_ivs[col_a]; col_a += 1
    kp = 1
    for m in range(m_int + 1):
      af_S[m] = H.add(af_S[m], H.mul_int(bk, kp))
      kp *= k
      af_dS[m] = H.add(af_dS[m], H.mul_int(bk, kp))
    af_rem_F += _up_mul(_up_mul(H.max_abs(bk), ((2 * k) ** (m_int + 1)) * inv_fmp1), u0_int_slack)
    af_rem_G += _up_mul(_up_mul(H.max_abs(bk), k * ((2 * k) ** m_int) * inv_fm), u0_int_slack)
  aF_re = {}; aF_im = {}; aG_re = {}; aG_im = {}
  fact = 1; p2 = 1
  for m in range(m_int + 1):
    if m > 0: fact *= m; p2 *= 2
    cf = H.div_int_pos(H.mul_int(af_S[m], p2), fact)
    r = m & 3
    if r == 0: aF_re[(m, 0, 0, 0)] = cf
    elif r == 1: aF_im[(m, 0, 0, 0)] = cf
    elif r == 2: aF_re[(m, 0, 0, 0)] = H.neg(cf)
    else: aF_im[(m, 0, 0, 0)] = H.neg(cf)
    if m < m_int:
      cg = H.div_int_pos(H.mul_int(af_dS[m], p2), fact)
      if r == 0: aG_re[(m, 0, 0, 0)] = cg
      elif r == 1: aG_im[(m, 0, 0, 0)] = cg
      elif r == 2: aG_re[(m, 0, 0, 0)] = H.neg(cg)
      else: aG_im[(m, 0, 0, 0)] = H.neg(cg)
  F_re3 = (p_add(F_re3[0], (aF_re, af_rem_F)), F_re3[1], F_re3[2])
  F_im3 = (p_add(F_im3[0], (aF_im, af_rem_F)), F_im3[1], F_im3[2])
  G_re3 = (p_add(G_re3[0], (p_mul(sin_u, (aG_re, 0))[0], p_mul(sin_u, (aG_re, 0))[1] + af_rem_G)), G_re3[1], G_re3[2])
  G_im3 = (p_add(G_im3[0], (p_mul(sin_u, (aG_im, 0))[0], p_mul(sin_u, (aG_im, 0))[1] + af_rem_G)), G_im3[1], G_im3[2])
  # --- Compute 3-channel p, I0*p', R_adj, and p*J' on [0, u0] ---
  q_3 = r3_scale(F_im3, H.from_int(-1))
  p_3 = r3_mul_p0(q_3, C_inv)
  p_max = p_bound_abs(p_3[0]) + p_bound_abs(p_3[1]) + p_bound_abs(p_3[2])
  I0_qp_3 = r3_mul_p0(r3_scale(G_re3, H.from_int(-1)), V3)
  I0_pp_3 = r3_mul_p0(r3_sub(I0_qp_3, r3_mul_p0(p_3, I0_Cp)), C_inv)
  b_over_pi = H.inv(H.mul_int(H.PI, 3))
  Radj_3 = r3_add(I0_pp_3, r3_scale(F_re3, H.from_rat(1, 3)))
  Radj_3 = (p_add(Radj_3[0], p_const(b_over_pi)), Radj_3[1], Radj_3[2])
  two_18 = H.exp(H.mul(H.from_rat(1, 8), H.LOG2))[1]
  adj_u_int = 0
  for tau in Gamma:
    c_sum = (H.max_abs(Radj_3[0][0].get(tau, Z))
        + H.max_abs(Radj_3[1][0].get(tau, Z))
        + H.max_abs(Radj_3[2][0].get(tau, Z)))
    if c_sum:
      a_p98 = H.add(alpha_map[tau], H.from_rat(9, 8))
      u0_p98 = H.exp(H.mul(a_p98, log_u0))[1]
      adj_u_int += _up_mul(c_sum, H.div((0, u0_p98), a_p98)[1])
  rem_tot = Radj_3[0][1] + Radj_3[1][1] + Radj_3[2][1]
  Ac_p98 = H.add(A_cut, H.from_rat(9, 8))
  u0_Ac_p98 = H.exp(H.mul(Ac_p98, log_u0))[1]
  adj_u_int += _up_mul(rem_tot, H.div((0, u0_Ac_p98), Ac_p98)[1])
  adj_int_crest = _up_mul(16 * two_18, adj_u_int)
  pJp_3 = r3_mul_p0(p_3, Jp_p)
  log_s0 = H.log(s0_iv)
  sn_omgl, cs_omgl = H.sincos(H.mul(omg_iv, log_s0))
  omg2 = H.sqr(omg_iv)
  signed_int = Z
  for tau in Gamma:
    c0 = pJp_3[0][0].get(tau, Z)
    cc = pJp_3[1][0].get(tau, Z)
    cs = pJp_3[2][0].get(tau, Z)
    if c0 == Z and cc == Z and cs == Z:
      continue
    gp1 = H.add(alpha_map[tau], (ONE, ONE))
    u0_gp1 = H.exp(H.mul(gp1, log_u0))
    if c0 != Z:
      signed_int = H.sub(signed_int, H.div(H.mul(c0, u0_gp1), gp1))
    if cc != Z or cs != Z:
      den = H.add(H.sqr(gp1), omg2)
      fac = H.div(u0_gp1, den)
      if cc != Z:
        ic = H.mul(fac, H.add(H.mul(gp1, cs_omgl), H.mul(omg_iv, sn_omgl)))
        signed_int = H.sub(signed_int, H.mul(cc, ic))
      if cs != Z:
        is_ = H.mul(fac, H.sub(H.mul(gp1, sn_omgl), H.mul(omg_iv, cs_omgl)))
        signed_int = H.sub(signed_int, H.mul(cs, is_))
  pJp_rem = pJp_3[0][1] + pJp_3[1][1] + pJp_3[2][1]
  Ac_p1 = H.add(A_cut, (ONE, ONE))
  u0_Ac_p1 = H.exp(H.mul(Ac_p1, log_u0))[1]
  int_rem_rad = _up_mul(pJp_rem, H.div((0, u0_Ac_p1), Ac_p1)[1])
  signed_int = (signed_int[0] - int_rem_rad, signed_int[1] + int_rem_rad)
  return {
    "eps_crest": eps_crest,
    "reH_min": reH_iv[0],
    "v_min": V_iv[0], "v_max": V_iv[1],
    "th_lo": th_lo, "th_hi": th_hi,
    "D_max": D_max, "p_max": p_max,
    "adj_int_crest": adj_int_crest,
    "signed_int_crest": signed_int,
  }
def verify_trough_cap(H, sig0_iv, mu_ivs, omg_iv, exps_p, poles_p, d_p, c_p_ivs,
           m0, ta_ivs, alphas_osc, alphas_real, cpoles, tpoles, d_a, c_a_ivs,
           D_t):
  """Rigorous 2-channel (L^0, L^1 = log(sig)) Taylor-log certification on sig = pi - s in [0, sig0].
    Every real Taylor element is (list[Box] of len D_t, rem_hi_int) representing
        f(sig) = sum_{n=0}^{D_t-1} a_n sig^n + r(sig),  |r(sig)| <= (rem_hi/2^B) * sig^{D_t}.
    """
  B = H.B; ONE = H.ONE; Z = (0, 0)
  mu1, mu2, mu3 = mu_ivs
  assert sig0_iv[1] < (ONE >> 2)
  for man, sh in tpoles:
    assert H.shift(sig0_iv, 2)[1] < H.from_dyadic(man, sh)[0], "sig0 too large for tpole"
  s0_hi = sig0_iv[1]
  def _up_mul(a_hi, b_hi):
    return -((-(a_hi * b_hi)) >> B)
  spow_hi = [ONE]
  for _ in range(2 * D_t + 3):
    spow_hi.append(_up_mul(spow_hi[-1], s0_hi))
  # --- Real Taylor ring of degree D (length D) ---
  def t_zero(D=D_t): return ([Z] * D, 0)
  def t_const(iv, D=D_t):
    c = [Z] * D; c[0] = iv; return (c, 0)
  def t_add(a, b):
    D = len(a[0])
    return ([H.add(a[0][i], b[0][i]) for i in range(D)], a[1] + b[1])
  def t_sub(a, b):
    D = len(a[0])
    return ([H.sub(a[0][i], b[0][i]) for i in range(D)], a[1] + b[1])
  def t_scale(a, iv):
    s_abs = H.max_abs(iv)
    return ([H.mul(v, iv) for v in a[0]], _up_mul(a[1], s_abs))
  def t_bound_poly(a):
    tot = 0
    for i, v in enumerate(a[0]):
      tot += _up_mul(H.max_abs(v), spow_hi[i])
    return tot
  def t_bound_abs(a):
    D = len(a[0])
    return t_bound_poly(a) + _up_mul(a[1], spow_hi[D])
  def t_enclose(a):
    D = len(a[0])
    rad = _up_mul(a[1], spow_hi[D])
    for i in range(1, D):
      rad += _up_mul(H.max_abs(a[0][i]), spow_hi[i])
    return (a[0][0][0] - rad, a[0][0][1] + rad)
  def t_mul(a, b):
    D = len(a[0])
    out = [Z] * D; rem = 0
    ca, ra = a; cb, rb = b
    for i in range(D):
      if ca[i] == Z: continue
      for j in range(D):
        if cb[j] == Z: continue
        p = H.mul(ca[i], cb[j])
        if i + j < D:
          out[i + j] = H.add(out[i + j], p)
        else:
          rem += _up_mul(H.max_abs(p), spow_hi[i + j - D])
    if ra or rb:
      ma = t_bound_poly(a); mb = t_bound_poly(b)
      rem += _up_mul(ma, rb) + _up_mul(mb, ra) + _up_mul(_up_mul(ra, rb), spow_hi[D])
    return (out, rem)
  def t_trunc(a, D_new):
    assert D_new <= len(a[0])
    rem = a[1]
    for i in range(D_new, len(a[0])):
      rem += _up_mul(H.max_abs(a[0][i]), spow_hi[i - D_new])
    return (a[0][:D_new], rem)
  def ct_zero(D=D_t): return (t_zero(D), t_zero(D))
  def ct_add(a, b): return (t_add(a[0], b[0]), t_add(a[1], b[1]))
  def ct_sub(a, b): return (t_sub(a[0], b[0]), t_sub(a[1], b[1]))
  def ct_conj(a): return (a[0], ([H.neg(v) for v in a[1][0]], a[1][1]))
  def ct_scale_r(a, iv): return (t_scale(a[0], iv), t_scale(a[1], iv))
  def ct_scale_c(a, z_iv):
    return (t_sub(t_scale(a[0], z_iv[0]), t_scale(a[1], z_iv[1])),
        t_add(t_scale(a[0], z_iv[1]), t_scale(a[1], z_iv[0])))
  def ct_mul(a, b):
    return (t_sub(t_mul(a[0], b[0]), t_mul(a[1], b[1])),
        t_add(t_mul(a[0], b[1]), t_mul(a[1], b[0])))
  def t_inv_1p(delta):
    D = len(delta[0])
    assert delta[0][0] == Z
    eta = t_bound_abs(delta); assert eta < (ONE >> 2)
    res = t_const((ONE, ONE), D); dpow = res
    for k in range(1, D):
      dpow = t_mul(dpow, delta)
      res = t_sub(res, dpow) if (k & 1) else t_add(res, dpow)
    dpow_n = t_mul(dpow, delta)
    inv_1m = H.inv(H.sub((ONE, ONE), (0, eta)))[1]
    return (res[0], res[1] + _up_mul(dpow_n[1], inv_1m))
  def ct_inv_1p(delta):
    D = len(delta[0][0])
    assert delta[0][0][0] == Z and delta[1][0][0] == Z
    eta = t_bound_abs(delta[0]) + t_bound_abs(delta[1])
    assert eta < (ONE >> 2)
    res = (t_const((ONE, ONE), D), t_zero(D)); dpow = res
    for k in range(1, D):
      dpow = ct_mul(dpow, delta)
      res = ct_sub(res, dpow) if (k & 1) else ct_add(res, dpow)
    dpow_n = ct_mul(dpow, delta)
    inv_1m = H.inv(H.sub((ONE, ONE), (0, eta)))[1]
    r_add = _up_mul(dpow_n[0][1] + dpow_n[1][1], inv_1m)
    return ((res[0][0], res[0][1] + r_add), (res[1][0], res[1][1] + r_add))
  def t_binom_1p(delta, p_num, p_den):
    D = len(delta[0])
    assert delta[0][0] == Z
    eta = t_bound_abs(delta); assert eta < (ONE >> 2)
    res = t_const((ONE, ONE), D); dpow = res; binom = (ONE, ONE)
    for k in range(1, D):
      binom = H.mul(binom, H.from_rat(p_num - (k - 1) * p_den, k * p_den))
      dpow = t_mul(dpow, delta)
      res = t_add(res, t_scale(dpow, binom))
    b_next = H.mul(binom, H.from_rat(p_num - (D - 1) * p_den, D * p_den))
    dpow_n = t_mul(dpow, delta)
    inv_1m = H.inv(H.sub((ONE, ONE), (0, eta)))[1]
    fac = ONE
    for _ in range(D + 1): fac = _up_mul(fac, inv_1m)
    return (res[0], res[1] + _up_mul(_up_mul(H.max_abs(b_next), fac), dpow_n[1]))
  def ct_log_1p(delta):
    D = len(delta[0][0])
    assert delta[0][0][0] == Z and delta[1][0][0] == Z
    eta = t_bound_abs(delta[0]) + t_bound_abs(delta[1])
    assert eta < (ONE >> 2)
    res = ct_zero(D); dpow = (t_const((ONE, ONE), D), t_zero(D))
    for k in range(1, D):
      dpow = ct_mul(dpow, delta)
      term = ct_scale_r(dpow, H.from_rat(1 if (k & 1) else -1, k))
      res = ct_add(res, term)
    dpow_n = ct_mul(dpow, delta)
    inv_1m = H.inv(H.sub((ONE, ONE), (0, eta)))[1]
    r_add = _up_mul(H.div_int_pos((0, dpow_n[0][1] + dpow_n[1][1]), D)[1], inv_1m)
    return ((res[0][0], res[0][1] + r_add), (res[1][0], res[1][1] + r_add))
  def ct_exp_small(z_ct):
    D = len(z_ct[0][0])
    assert z_ct[0][0][0] == Z and z_ct[1][0][0] == Z
    eta = t_bound_abs(z_ct[0]) + t_bound_abs(z_ct[1])
    assert eta < (ONE >> 2)
    res = (t_const((ONE, ONE), D), t_zero(D)); zp = res; fact = 1
    for k in range(1, D):
      fact *= k; zp = ct_mul(zp, z_ct)
      res = ct_add(res, ct_scale_r(zp, H.from_rat(1, fact)))
    zp_n = ct_mul(zp, z_ct)
    r_add = _up_mul(H.from_rat(2, fact * D)[1], zp_n[0][1] + zp_n[1][1])
    return ((res[0][0], res[0][1] + r_add), (res[1][0], res[1][1] + r_add))
  def ct_exp_ic(c_iv, D=D_t):
    re_c = [Z] * D; im_c = [Z] * D; cp = (ONE, ONE); fact = 1
    for k in range(D):
      t = H.div_int_pos(cp, fact)
      r = k & 3
      if r == 0: re_c[k] = t
      elif r == 1: im_c[k] = t
      elif r == 2: re_c[k] = H.neg(t)
      else: im_c[k] = H.neg(t)
      cp = H.mul(cp, c_iv); fact *= (k + 1)
    rem = H.div_int_pos((0, H.max_abs(cp)), fact)[1]
    return ((re_c, rem), (im_c, rem))
  em_isig = ct_exp_ic(H.from_int(-1), D_t)
  z_ct = ct_scale_r(em_isig, H.from_int(-1))
  w_ct = ct_add((t_const((ONE, ONE), D_t), t_zero(D_t)), em_isig)
  dw_ct = ct_scale_r(ct_sub(w_ct, (t_const(H.from_int(2), D_t), t_zero(D_t))), H.from_rat(1, 2))
  dw_ct[0][0][0] = Z; dw_ct[1][0][0] = Z
  log_w_var = ct_log_1p(dw_ct)
  em_isig2 = ct_exp_ic(H.from_rat(-1, 2), D_t)
  eh_ct = (t_scale(em_isig2[1], H.from_int(-1)), em_isig2[0])
  sin_sh = em_isig2[0]
  cos_sh = t_scale(em_isig2[1], H.from_int(-1))
  rho_t = t_scale(sin_sh, H.from_int(2))
  et0_ct = ct_exp_ic(H.from_rat(1, 6), D_t)
  def build_w_nu_trough(nu_re, nu_im):
    """w^{nu} = 2^{nu} * exp(nu * log(w/2)) at trough (analytic in sig!)."""
    l2_r = H.mul(nu_re, H.LOG2); l2_i = H.mul(nu_im, H.LOG2)
    pref = H.cexp((l2_r, l2_i))
    z_arg = ct_scale_c(log_w_var, (nu_re, nu_im))
    return ct_scale_c(ct_exp_small(z_arg), pref)
  # --- Build primal H, D on trough cap [0, sig0] ---
  H_ct = (t_const((ONE, ONE), D_t), t_zero(D_t))
  D_ct = ct_zero(D_t)
  col = 0
  for n0, n1, n2, n3 in exps_p:
    cj = c_p_ivs[col]; col += 1
    a_iv = H.add(H.add(H.from_int(n0), H.mul_int(mu1, n1)),
          H.add(H.mul_int(mu2, n2), H.mul_int(mu3, n3)))
    wa = build_w_nu_trough(a_iv, Z)
    H_ct = ct_add(H_ct, ct_scale_r(wa, cj))
    D_ct = ct_add(D_ct, ct_scale_r(ct_mul(eh_ct, wa), H.mul(cj, a_iv)))
  tw_m2 = ct_scale_r(dw_ct, H.from_int(2))
  p_c0 = Z; p_Sm = [Z] * D_t; p_dSm = [Z] * D_t
  for (man, sh) in poles_p:
    cj = c_p_ivs[col]; col += 1
    t_iv = H.from_dyadic(man, sh)
    a_t = H.add(H.from_int(2), t_iv); inv_a = H.inv(a_t)
    p_c0 = H.add(p_c0, H.mul(cj, H.div(H.from_int(2), a_t)))
    pf = H.mul(cj, H.mul(t_iv, inv_a))
    pg = H.mul(cj, H.mul(t_iv, H.sqr(inv_a)))
    ap = (ONE, ONE)
    for m in range(D_t):
      s_m = 1 if (m & 1) else -1
      if m >= 1:
        p_Sm[m] = H.add(p_Sm[m], H.mul_int(H.mul(pf, ap), s_m))
      p_dSm[m] = H.add(p_dSm[m], H.mul_int(H.mul(pg, ap), (m + 1) * (-s_m)))
      ap = H.mul(ap, inv_a)
  tw_pow = (t_const((ONE, ONE), D_t), t_zero(D_t))
  H_ct = ct_add(H_ct, (t_const(p_c0, D_t), t_zero(D_t)))
  d_poly = ct_zero(D_t)
  for m in range(D_t):
    if m >= 1:
      tw_pow = ct_mul(tw_pow, tw_m2)
      H_ct = ct_add(H_ct, ct_scale_r(tw_pow, p_Sm[m]))
    d_poly = ct_add(d_poly, ct_scale_r(tw_pow, p_dSm[m]))
  D_ct = ct_add(D_ct, ct_mul(eh_ct, ct_mul(w_ct, d_poly)))
  sum_cp_abs = sum(H.max_abs(c_p_ivs[len(exps_p) + j]) for j in range(len(poles_p)))
  r_pole_tr = (sum_cp_abs >> (D_t - 2)) + 1
  H_ct = ((H_ct[0][0], H_ct[0][1] + r_pole_tr), (H_ct[1][0], H_ct[1][1] + r_pole_tr))
  D_ct = ((D_ct[0][0], D_ct[0][1] + (2 * D_t + 2) * r_pole_tr), (D_ct[1][0], D_ct[1][1] + (2 * D_t + 2) * r_pole_tr))
  f_S = [Z] * D_t; f_dS = [Z] * D_t; f_rem_H = 0; f_rem_D = 0
  fact_Dt = 1
  for m in range(1, D_t + 1): fact_Dt *= m
  inv_fDt = H.from_rat(1, fact_Dt)[1]
  for k in range(1, d_p + 1):
    dk = c_p_ivs[col]; col += 1
    dk_s = H.neg(dk) if (k & 1) else dk
    kp = 1
    for m in range(D_t):
      f_S[m] = H.add(f_S[m], H.mul_int(dk_s, kp))
      kp *= k
      f_dS[m] = H.add(f_dS[m], H.mul_int(dk_s, kp))
    f_rem_H += _up_mul(H.max_abs(dk), (k ** D_t) * inv_fDt)
    f_rem_D += _up_mul(H.max_abs(dk), 2 * (k ** (D_t + 1)) * inv_fDt)
  sum_dk = Z
  for k in range(d_p): sum_dk = H.add(sum_dk, c_p_ivs[len(exps_p) + len(poles_p) + k])
  fh_re = [Z] * D_t; fh_im = [Z] * D_t; fd_re = [Z] * D_t; fd_im = [Z] * D_t
  fh_re[0] = sum_dk
  fact = 1
  for m in range(D_t):
    if m > 0: fact *= m
    cf = H.div_int_pos(f_S[m], fact)
    cg = H.div_int_pos(f_dS[m], fact)
    r = m & 3
    if r == 0:
      fh_re[m] = H.sub(fh_re[m], cf); fd_re[m] = cg
    elif r == 1:
      fh_im[m] = H.add(fh_im[m], cf); fd_im[m] = H.neg(cg)
    elif r == 2:
      fh_re[m] = H.add(fh_re[m], cf); fd_re[m] = H.neg(cg)
    else:
      fh_im[m] = H.sub(fh_im[m], cf); fd_im[m] = cg
  H_ct = ct_add(H_ct, ((fh_re, f_rem_H), (fh_im, f_rem_H)))
  D_ct = ct_add(D_ct, ((t_mul(rho_t, (fd_im, f_rem_D))[0], t_mul(rho_t, (fd_im, f_rem_D))[1]),
            (t_scale(t_mul(rho_t, (fd_re, f_rem_D)), H.from_int(-1)))))
  Hc_ct = ct_conj(H_ct)
  V2_t = t_add(t_mul(H_ct[0], H_ct[0]), t_mul(H_ct[1], H_ct[1]))
  v2_0 = V2_t[0][0]; assert v2_0[0] > (ONE >> 1)
  inv_v2_0 = H.inv(v2_0)
  dV2_t = t_scale(V2_t, inv_v2_0); dV2_t[0][0] = Z
  v0_iv = H.sqrt(v2_0); inv_v0_iv = H.inv(v0_iv)
  V_t = t_scale(t_binom_1p(dV2_t, 1, 2), v0_iv)
  V_inv_t = t_scale(t_binom_1p(dV2_t, -1, 2), inv_v0_iv)
  V3_t = t_mul(V2_t, V_t)
  I0_t = t_mul(sin_sh, V3_t)
  V4_t = t_mul(V2_t, V2_t)
  re_DHc_t = t_add(t_mul(D_ct[0], H_ct[0]), t_mul(D_ct[1], H_ct[1]))
  et0_Hc_t = ct_mul(et0_ct, Hc_ct)
  R_t = t_sub(t_add(t_mul(cos_sh, V4_t), t_scale(t_mul(V2_t, re_DHc_t), H.from_int(3))),
        t_scale(et0_Hc_t[1], H.from_int(2)))
  Jp_t = t_mul(R_t, V_inv_t)
  reH_iv = t_enclose(H_ct[0]); assert reH_iv[0] > (ONE >> 1)
  V_iv = t_enclose(V_t)
  D_max = t_bound_abs(D_ct[0]) + t_bound_abs(D_ct[1])
  S_t = t_mul(et0_Hc_t[1], V_inv_t)
  C_t = t_mul(et0_Hc_t[0], V_inv_t)
  assert H_ct[1][0][0][0] <= 0 <= H_ct[1][0][0][1]
  s_slope_rad = _up_mul(S_t[1], spow_hi[D_t - 1])
  for n in range(2, D_t):
    s_slope_rad += _up_mul(H.max_abs(S_t[0][n]), spow_hi[n - 1])
  assert S_t[0][1][0] - s_slope_rad > 0, f"Trough sin(theta) slope not positive!"
  assert t_bound_abs(S_t) < (ONE >> 1) and t_enclose(C_t)[0] > (ONE >> 1)
  pi_m_s0 = H.sub(H.PI, sig0_iv)
  inv_pi_18 = H.exp(H.mul(H.from_rat(-1, 8), H.log(pi_m_s0)))[1]
  eps_trough = _up_mul(t_bound_abs(R_t), inv_pi_18)
  c0_t = C_t[0][0]; inv_c0_t = H.inv(c0_t)
  dC_t = t_scale(C_t, inv_c0_t); dC_t[0][0] = Z
  C_inv_t = t_scale(t_inv_1p(dC_t), inv_c0_t)
  V2_inv_t = t_scale(t_inv_1p(dV2_t), inv_v2_0)
  im_DHc_t = t_sub(t_mul(D_ct[1], H_ct[0]), t_mul(D_ct[0], H_ct[1]))
  im_DoH_t = t_mul(im_DHc_t, V2_inv_t)
  I0_Cp_t = t_add(
    t_scale(t_mul(I0_t, S_t), H.from_rat(1, 6)),
    t_scale(t_mul(V3_t, t_mul(S_t, im_DoH_t)), H.from_rat(1, 2)),
  )
  # --- 2-Channel (L^0, L^1) Taylor-Log for Adjoint F_H and z*F_H' ---
  D1 = D_t + 1
  em_isig_1 = ct_exp_ic(H.from_int(-1), D1)
  z_1 = ct_scale_r(em_isig_1, H.from_int(-1))
  zp1_1 = ct_sub((t_const((ONE, ONE), D1), t_zero(D1)), em_isig_1)
  zp1_1[0][0][0] = Z; zp1_1[1][0][0] = Z
  Gm_1 = (t_const(ta_ivs[0], D1), t_zero(D1))
  zGmp_1 = ct_zero(D1)
  zp_p1 = (t_const((ONE, ONE), D1), t_zero(D1))
  for m in range(1, m0 + 1):
    zGmp_1 = ct_add(zGmp_1, ct_scale_r(ct_mul(z_1, zp_p1), H.mul_int(ta_ivs[m], m)))
    zp_p1 = ct_mul(zp_p1, zp1_1)
    Gm_1 = ct_add(Gm_1, ct_scale_r(zp_p1, ta_ivs[m]))
  assert Gm_1[1][0][0] == Z
  imGm_div_sig = (Gm_1[1][0][1:D1], Gm_1[1][1])
  Gm_ct = (t_trunc(Gm_1[0], D_t), t_trunc(Gm_1[1], D_t))
  zGmp_ct = (t_trunc(zGmp_1[0], D_t), t_trunc(zGmp_1[1], D_t))
  sinc_h_c = [Z] * D_t; fact = 1
  for k in range(D_t):
    fact *= (k + 1)
    if k % 2 == 0:
      sinc_h_c[k] = H.shift(H.from_rat(1 if (k // 2) % 2 == 0 else -1, fact), -k)
  sinc_h_rem = H.shift(H.from_rat(1, fact * (D_t + 1)), -D_t)[1]
  ds_h = t_sub(t_const((ONE, ONE), D_t), (sinc_h_c, sinc_h_rem)); ds_h[0][0] = Z
  eta_h = t_bound_abs(ds_h); assert eta_h < (ONE >> 4)
  lsinc_h = t_zero(D_t); dp = t_const((ONE, ONE), D_t)
  for k in range(1, D_t // 2 + 1):
    dp = t_mul(dp, ds_h)
    lsinc_h = t_sub(lsinc_h, t_scale(dp, H.from_rat(1, k)))
  dp_n = t_mul(dp, ds_h)
  lsinc_h = (lsinc_h[0], lsinc_h[1] + _up_mul(dp_n[1], H.inv(H.sub((ONE, ONE), (0, eta_h)))[1]))
  im_log1pz_c = [Z] * D_t; im_log1pz_c[0] = H.HALF_PI; im_log1pz_c[1] = H.from_rat(-1, 2)
  log1pz_L0 = (lsinc_h, (im_log1pz_c, 0))
  F_re0, F_im0 = ct_mul(Gm_ct, log1pz_L0)
  F_re1, F_im1 = Gm_ct
  inv_sinc_h = t_inv_1p(t_scale(ds_h, H.from_int(-1)))
  sig2_cot = t_mul(sin_sh, inv_sinc_h)
  zGp_log0 = ct_mul(zGmp_ct, log1pz_L0)
  qp_0 = t_add(t_sub(t_scale(zGp_log0[0], H.from_int(-1)), t_scale(Gm_ct[0], H.from_rat(1, 2))),
        t_mul(imGm_div_sig, sig2_cot))
  qp_1 = t_scale(zGmp_ct[0], H.from_int(-1))
  Fs_re = t_zero(D_t); Fs_im = t_zero(D_t); zFsp_re = t_zero(D_t)
  w_inv_ct = ct_scale_r(ct_inv_1p(dw_ct), H.from_rat(1, 2))
  neg_z_winv = ct_scale_r(ct_mul(z_ct, w_inv_ct), H.from_int(-1))
  col_a = 0
  for n0, n1, n2, n3 in alphas_osc:
    cc = c_a_ivs[col_a]; cs = c_a_ivs[col_a + 1]; col_a += 2
    a_iv = H.add(H.add(H.from_int(n0), H.mul_int(mu1, n1)),
          H.add(H.mul_int(mu2, n2), H.mul_int(mu3, n3)))
    wp = build_w_nu_trough(a_iv, omg_iv)
    wm = build_w_nu_trough(a_iv, H.neg(omg_iv))
    bc = ct_sub(ct_scale_r(ct_add(wp, wm), H.from_rat(1, 2)), (t_const((ONE, ONE), D_t), t_zero(D_t)))
    dif = ct_scale_r(ct_sub(wp, wm), H.from_rat(1, 2))
    bs = (dif[1], t_scale(dif[0], H.from_int(-1)))
    Fs_re = t_add(Fs_re, t_add(t_scale(bc[0], cc), t_scale(bs[0], cs)))
    Fs_im = t_add(Fs_im, t_add(t_scale(bc[1], cc), t_scale(bs[1], cs)))
    d1 = ct_mul(neg_z_winv, ct_scale_c(wp, (a_iv, omg_iv)))
    d2 = ct_mul(neg_z_winv, ct_scale_c(wm, (a_iv, H.neg(omg_iv))))
    dbc_re = t_scale(t_add(d1[0], d2[0]), H.from_rat(1, 2))
    dbs_re = t_scale(t_sub(d1[1], d2[1]), H.from_rat(1, 2))
    zFsp_re = t_add(zFsp_re, t_add(t_scale(dbc_re, cc), t_scale(dbs_re, cs)))
  for n0, n1, n2, n3 in alphas_real:
    cj = c_a_ivs[col_a]; col_a += 1
    a_iv = H.add(H.add(H.from_int(n0), H.mul_int(mu1, n1)),
          H.add(H.mul_int(mu2, n2), H.mul_int(mu3, n3)))
    wa = build_w_nu_trough(a_iv, Z)
    wa_m1 = ct_sub(wa, (t_const((ONE, ONE), D_t), t_zero(D_t)))
    Fs_re = t_add(Fs_re, t_scale(wa_m1[0], cj))
    Fs_im = t_add(Fs_im, t_scale(wa_m1[1], cj))
    da = ct_scale_r(ct_mul(neg_z_winv, wa), a_iv)
    zFsp_re = t_add(zFsp_re, t_scale(da[0], cj))
  cp_c0 = Z; cp_Sm = [Z] * D_t; cp_dSm = [Z] * D_t; sum_ca_cp = 0
  for (man, sh) in cpoles:
    cj = c_a_ivs[col_a]; col_a += 1; sum_ca_cp += H.max_abs(cj)
    t_iv = H.from_dyadic(man, sh); a_t = H.add(H.from_int(2), t_iv); inv_a = H.inv(a_t)
    c0_j = H.sub(H.div(H.from_int(2), a_t), H.inv(H.add((ONE, ONE), t_iv)))
    cp_c0 = H.add(cp_c0, H.mul(cj, c0_j))
    pf = H.mul(cj, H.mul(t_iv, inv_a))
    pg = H.mul(cj, H.mul(t_iv, H.sqr(inv_a)))
    ap = (ONE, ONE)
    for m in range(D_t):
      s_m = 1 if (m & 1) else -1
      if m >= 1: cp_Sm[m] = H.add(cp_Sm[m], H.mul_int(H.mul(pf, ap), s_m))
      cp_dSm[m] = H.add(cp_dSm[m], H.mul_int(H.mul(pg, ap), (m + 1) * (-s_m)))
      ap = H.mul(ap, inv_a)
  Fs_re = t_add(Fs_re, t_const(cp_c0, D_t))
  tw_pow = (t_const((ONE, ONE), D_t), t_zero(D_t))
  cp_dp = ct_zero(D_t)
  for m in range(D_t):
    if m >= 1:
      tw_pow = ct_mul(tw_pow, tw_m2)
      Fs_re = t_add(Fs_re, t_scale(tw_pow[0], cp_Sm[m]))
      Fs_im = t_add(Fs_im, t_scale(tw_pow[1], cp_Sm[m]))
    cp_dp = ct_add(cp_dp, ct_scale_r(tw_pow, cp_dSm[m]))
  zcp_d = ct_scale_r(ct_mul(z_ct, cp_dp), H.from_int(-1))
  r_cp_tr = (sum_ca_cp >> (D_t - 2)) + 1
  Fs_re = (Fs_re[0], Fs_re[1] + r_cp_tr); Fs_im = (Fs_im[0], Fs_im[1] + r_cp_tr)
  zFsp_re = t_add(zFsp_re, (zcp_d[0][0], zcp_d[0][1] + (D_t + 2) * r_cp_tr))
  zp1_ct = (t_trunc(zp1_1[0], D_t), t_trunc(zp1_1[1], D_t))
  tp_c0 = Z; tp_Sm = [Z] * D_t; tp_dSm = [Z] * D_t; tp_rem_F = 0; tp_rem_G = 0
  for (man, sh) in tpoles:
    cj = c_a_ivs[col_a]; col_a += 1
    tau_iv = H.from_dyadic(man, sh); inv_tau = H.inv(tau_iv)
    tp_c0 = H.sub(tp_c0, H.div(cj, H.add((ONE, ONE), tau_iv)))
    tp = inv_tau
    for m in range(1, D_t):
      term = H.mul(cj, tp)
      if (m & 1) == 0: term = H.neg(term)
      tp_Sm[m] = H.add(tp_Sm[m], term)
      tp_dSm[m - 1] = H.add(tp_dSm[m - 1], H.mul_int(term, m))
      tp = H.mul(tp, inv_tau)
    term_last = H.mul(cj, tp)
    if (D_t & 1) == 0: term_last = H.neg(term_last)
    tp_dSm[D_t - 1] = H.add(tp_dSm[D_t - 1], H.mul_int(term_last, D_t))
    tp_rem_F += _up_mul(H.max_abs(cj), tp[1])
    tp_rem_G += (2 * D_t + 1) * _up_mul(H.max_abs(cj), H.mul(tp, inv_tau)[1])
  Fs_re = t_add(Fs_re, t_const(tp_c0, D_t))
  zp_pow = (t_const((ONE, ONE), D_t), t_zero(D_t))
  tp_dp = ct_zero(D_t)
  for m in range(D_t):
    if m >= 1:
      zp_pow = ct_mul(zp_pow, zp1_ct)
      Fs_re = t_add(Fs_re, t_scale(zp_pow[0], tp_Sm[m]))
      Fs_im = t_add(Fs_im, t_scale(zp_pow[1], tp_Sm[m]))
    tp_dp = ct_add(tp_dp, ct_scale_r(zp_pow, tp_dSm[m]))
  ztp_d = ct_mul(z_ct, tp_dp)
  Fs_re = (Fs_re[0], Fs_re[1] + tp_rem_F); Fs_im = (Fs_im[0], Fs_im[1] + tp_rem_F)
  zFsp_re = t_add(zFsp_re, (ztp_d[0][0], ztp_d[0][1] + tp_rem_G))
  af_S = [Z] * D_t; af_dS = [Z] * D_t; af_rem_F = 0; af_rem_G = 0
  for k in range(1, d_a + 1):
    bk = c_a_ivs[col_a]; col_a += 1
    bk_s = H.neg(bk) if (k & 1) else bk
    kp = 1
    for m in range(D_t):
      af_S[m] = H.add(af_S[m], H.mul_int(bk_s, kp))
      kp *= k
      af_dS[m] = H.add(af_dS[m], H.mul_int(bk_s, kp))
    af_rem_F += _up_mul(H.max_abs(bk), (k ** D_t) * inv_fDt)
    af_rem_G += _up_mul(H.max_abs(bk), (k ** (D_t + 1)) * inv_fDt)
  af_re = [Z] * D_t; af_im = [Z] * D_t; ag_re = [Z] * D_t
  fact = 1
  for m in range(D_t):
    if m > 0: fact *= m
    cf = H.div_int_pos(af_S[m], fact); cg = H.div_int_pos(af_dS[m], fact)
    r = m & 3
    if r == 0: af_re[m] = cf; ag_re[m] = cg
    elif r == 1: af_im[m] = H.neg(cf)
    elif r == 2: af_re[m] = H.neg(cf); ag_re[m] = H.neg(cg)
    else: af_im[m] = cf
  Fs_re = t_add(Fs_re, (af_re, af_rem_F))
  Fs_im = t_add(Fs_im, (af_im, af_rem_F))
  zFsp_re = t_add(zFsp_re, (ag_re, af_rem_G))
  F_re0 = t_add(F_re0, Fs_re)
  F_im0 = t_add(F_im0, Fs_im)
  qp_0 = t_sub(qp_0, zFsp_re)
  # 2-channel p, I0*p', R_adj, and p*J'
  p_0 = t_mul(t_scale(F_im0, H.from_int(-1)), C_inv_t)
  p_1 = t_mul(t_scale(F_im1, H.from_int(-1)), C_inv_t)
  assert F_im1[0][0] == Z
  abs_log_s0 = H.neg(H.log(sig0_iv))[1]
  p1_log_max = _up_mul(_up_mul(p_1[1], spow_hi[D_t]), abs_log_s0)
  for n in range(1, D_t):
    p1_log_max += _up_mul(_up_mul(H.max_abs(p_1[0][n]), spow_hi[n]), abs_log_s0)
  p_max = t_bound_abs(p_0) + p1_log_max
  I0_pp_0 = t_mul(t_sub(t_mul(I0_t, qp_0), t_mul(p_0, I0_Cp_t)), C_inv_t)
  I0_pp_1 = t_mul(t_sub(t_mul(I0_t, qp_1), t_mul(p_1, I0_Cp_t)), C_inv_t)
  b_over_pi = H.inv(H.mul_int(H.PI, 3))
  Ra_0 = t_add(t_add(I0_pp_0, t_scale(F_re0, H.from_rat(1, 3))), t_const(b_over_pi, D_t))
  Ra_1 = t_add(I0_pp_1, t_scale(F_re1, H.from_rat(1, 3)))
  log_s0 = H.log(sig0_iv)
  def int_sig_pow(n):
    return H.div_int_pos(H.exp(H.mul_int(log_s0, n + 1)), n + 1)
  def int_sig_pow_log(n):
    ip = int_sig_pow(n)
    return H.mul(ip, H.sub(log_s0, H.from_rat(1, n + 1)))
  pi_18 = H.exp(H.mul(H.from_rat(1, 8), H.log(H.PI)))[1]
  adj_int_raw = 0
  for n in range(D_t):
    c0_a = H.max_abs(Ra_0[0][n]); c1_a = H.max_abs(Ra_1[0][n])
    if c0_a: adj_int_raw += _up_mul(c0_a, int_sig_pow(n)[1])
    if c1_a: adj_int_raw += _up_mul(c1_a, H.neg(int_sig_pow_log(n))[1])
  adj_int_raw += _up_mul(Ra_0[1], int_sig_pow(D_t)[1])
  adj_int_raw += _up_mul(Ra_1[1], H.neg(int_sig_pow_log(D_t))[1])
  adj_int_trough = _up_mul(8 * pi_18, adj_int_raw)
  pJp_0 = t_mul(p_0, Jp_t)
  pJp_1 = t_mul(p_1, Jp_t)
  signed_int = Z
  for n in range(D_t):
    if pJp_0[0][n] != Z:
      signed_int = H.add(signed_int, H.mul(pJp_0[0][n], int_sig_pow(n)))
    if pJp_1[0][n] != Z:
      signed_int = H.add(signed_int, H.mul(pJp_1[0][n], int_sig_pow_log(n)))
  rem_rad = _up_mul(pJp_0[1], int_sig_pow(D_t)[1]) + _up_mul(pJp_1[1], H.neg(int_sig_pow_log(D_t))[1])
  signed_int = H.scale(signed_int, H.from_rat(-1, 2)) if hasattr(H, "scale") else H.shift(H.neg(signed_int), -1)
  rem_rad_h = (rem_rad + 1) >> 1
  signed_int = (signed_int[0] - rem_rad_h, signed_int[1] + rem_rad_h)
  return {
    "eps_trough": eps_trough,
    "reH_min": reH_iv[0],
    "v_min": V_iv[0], "v_max": V_iv[1],
    "D_max": D_max, "p_max": p_max,
    "adj_int_trough": adj_int_trough,
    "signed_int_trough": signed_int,
  }
def prepare_cbox_helpers(C, mu_ivs_c, omg_c, exps_p, poles_p, d_p, c_p_c,
            m0, ta_c, alphas_osc, alphas_real, cpoles, tpoles, d_a, c_a_c):
  """Precompute CBox (C) helpers for fast, zero-bisection E_4 ellipse and real-segment certification.
    Uses:
      - Exact real-scalar bounds B_{H-1}, B_D, B_F, B_G on rectangular envelopes via triangle inequality,
      - M=80 point Joukowsky DFT of H_+(zeta(phi)) on dE_4 with Cauchy strip tail from E_{11/2},
      - Harmonic Minimum Principle & Max Modulus Principle from dE_4 to all of E_4-bar.
    """
  ONE = C.ONE; Z = (0, 0)
  mu1, mu2, mu3 = mu_ivs_c
  exp_p_a = [C.add(C.add(C.from_int(n0), C.mul_int(mu1, n1)),
          C.add(C.mul_int(mu2, n2), C.mul_int(mu3, n3))) for n0, n1, n2, n3 in exps_p]
  osc_a = [C.add(C.add(C.from_int(n0), C.mul_int(mu1, n1)),
         C.add(C.mul_int(mu2, n2), C.mul_int(mu3, n3))) for n0, n1, n2, n3 in alphas_osc]
  real_a = [C.add(C.add(C.from_int(n0), C.mul_int(mu1, n1)),
          C.add(C.mul_int(mu2, n2), C.mul_int(mu3, n3))) for n0, n1, n2, n3 in alphas_real]
  poles_p_c = [C.from_dyadic(m, sh) for m, sh in poles_p]
  cpoles_c = [C.from_dyadic(m, sh) for m, sh in cpoles]
  tpoles_c = [C.from_dyadic(m, sh) for m, sh in tpoles]
  cpoles_c0_hi = [C.inv(C.add((ONE, ONE), t))[1] for t in cpoles_c]
  tpoles_c0_hi = [C.inv(C.add((ONE, ONE), t))[1] for t in tpoles_c]
  off_p_pol = len(exps_p) + len(poles_p)
  cp_pow = c_p_c[:len(exps_p)]
  cp_pole = c_p_c[len(exps_p):off_p_pol]
  cp_four = c_p_c[off_p_pol:]
  cp_pow_abs = [C.max_abs(v) for v in cp_pow]
  cp_pole_abs = [C.max_abs(v) for v in cp_pole]
  cp_four_abs = [C.max_abs(v) for v in cp_four]
  S_suf_c = [Z] * d_p
  acc_s = Z
  for m in range(d_p - 1, -1, -1):
    acc_s = C.add(acc_s, cp_four[m])
    S_suf_c[m] = acc_s
  i1 = 2 * len(alphas_osc)
  i2 = i1 + len(alphas_real)
  i3 = i2 + len(cpoles)
  off_a_pol = i3 + len(tpoles)
  ta_abs = [C.max_abs(v) for v in ta_c]
  ca_osc_abs = [(C.max_abs(c_a_c[2 * j]), C.max_abs(c_a_c[2 * j + 1])) for j in range(len(alphas_osc))]
  ca_real_abs = [C.max_abs(v) for v in c_a_c[i1:i2]]
  ca_cp_abs = [C.max_abs(v) for v in c_a_c[i2:i3]]
  ca_tp_abs = [C.max_abs(v) for v in c_a_c[i3:off_a_pol]]
  ca_f_abs = [C.max_abs(v) for v in c_a_c[off_a_pol:]]
  e_pi_omg_hi = C.exp(C.mul(C.PI, omg_c))[1]
  osc_hypot_hi = [C.sqrt(C.add(C.sqr(a), C.sqr(omg_c)))[1] for a in osc_a]
  M_DFT = 144
  K_DFT = (M_DFT >> 1) - 1
  dft_sin = [None] * M_DFT
  dft_cos = [None] * M_DFT
  for r_i in range(M_DFT):
    ang = C.div_int_pos(C.mul_int(C.PI, 2 * r_i), M_DFT)
    sn, cs = C.sincos(ang)
    dft_sin[r_i] = sn; dft_cos[r_i] = cs
  ALIAS_FAC_HI = C.from_rat(44 * (8 ** (M_DFT >> 1)), 3 * (11 ** (M_DFT >> 1)))[1]
  def _up_mul(a, b):
    return -((-(a * b)) >> C.B)
  def _dn_mul(a, b):
    return (a * b) >> C.B
  def _rect_bounds(xmin_lo, xmax_hi, ymax_hi, need_adj=True):
    """Rigorous upper bounds on |H-1|, |D| (and |F_H|, |z*F_H'| if need_adj) over
        Omega = [xmin_lo, xmax_hi] x [-ymax_hi, ymax_hi].
        Primal H is holomorphic on {0 < Re(s) < 2*pi}; adjoint F_H on {0 < Re(s) < pi}.
        """
    assert xmin_lo > 0 and xmax_hi < (C.PI[0] << 1), "Omega leaves (0, 2*pi)"
    ey = C.exp((ymax_hi, ymax_hi))
    rmax = ey[1]
    rmin = C.inv(ey)[0]
    eyh = C.exp((ymax_hi >> 1, (ymax_hi + 1) >> 1))
    eh_max = eyh[1]
    eh_min = C.inv(eyh)[0]
    s_xmin, _ = C.sincos((xmin_lo >> 1, (xmin_lo + 1) >> 1))
    s_xmax, _ = C.sincos((xmax_hi >> 1, (xmax_hi + 1) >> 1))
    sin_h_min = s_xmin[0] if s_xmin[0] < s_xmax[0] else s_xmax[0]
    assert sin_h_min > 0
    if xmin_lo <= C.PI[1] and xmax_hi >= C.PI[0]:
      sin_h_max = ONE
    else:
      sin_h_max = s_xmin[1] if s_xmin[1] > s_xmax[1] else s_xmax[1]
    wmin = _dn_mul(eh_min << 1, sin_h_min)
    assert wmin > 0
    rm1 = rmax - ONE
    wmax = C.sqrt(C.add(C.sqr((0, rm1)), C.shift(C.mul((0, rmax), C.sqr((0, sin_h_max))), 2)))[1]
    esh = eh_max - eh_min
    rhomax = C.sqrt(C.add(C.sqr((0, esh)), C.shift(C.sqr((0, sin_h_max)), 2)))[1]
    lwmax = C.log((wmax, wmax))
    BHm1 = 0; BD = 0
    for idx, a_iv in enumerate(exp_p_a):
      wa_hi = C.exp(C.mul(a_iv, lwmax))[1]
      c_hi = cp_pow_abs[idx]
      BHm1 += _up_mul(c_hi, wa_hi)
      BD += _up_mul(_up_mul(c_hi, a_iv[1]), _up_mul(eh_max, wa_hi))
    in_trough_rhp = (xmin_lo > C.HALF_PI[1]) and (xmax_hi < C.add(C.PI, C.HALF_PI)[0])
    smin2_4r = _dn_mul(rmin << 2, _dn_mul(sin_h_min, sin_h_min))
    for idx, tv in enumerate(poles_p_c):
      c_hi = cp_pole_abs[idx]
      one_pt_lo = ONE + tv[0]
      if in_trough_rhp:
        dmin = one_pt_lo
      else:
        gap = one_pt_lo - rmax if one_pt_lo > rmax else 0
        v2 = _dn_mul(gap, gap) + _dn_mul(one_pt_lo, smin2_4r)
        dmin = C.sqrt((v2, v2))[0]
      assert dmin > 0
      inv_d = C.inv((dmin, dmin))[1]
      BHm1 += _up_mul(c_hi, _up_mul(wmax, inv_d))
      BD += _up_mul(c_hi, _up_mul(eh_max, _up_mul(wmax, _up_mul(tv[1], _up_mul(inv_d, inv_d)))))
    rk = ONE
    for k in range(1, d_p + 1):
      c_hi = cp_four_abs[k - 1]
      rk_prev = rk
      rk = _up_mul(rk, rmax)
      t1 = ONE + rk
      t2 = k * _up_mul(wmax, rk_prev)
      BHm1 += _up_mul(c_hi, t1 if t1 < t2 else t2)
      BD += _up_mul(c_hi * k, _up_mul(rhomax, rk))
    if not need_adj:
      return BHm1, BD
    assert xmax_hi < C.PI[0], "Adjoint Omega crosses s = pi"
    smin_lo = C.PI[0] - xmax_hi
    smax_hi = C.PI[1] - xmin_lo
    assert smin_lo > 0 and smax_hi < C.PI[0]
    ss_min, _ = C.sincos((smin_lo >> 1, (smin_lo + 1) >> 1))
    ss_max, _ = C.sincos((smax_hi >> 1, (smax_hi + 1) >> 1))
    sin_s_min = ss_min[0]; sin_s_max = ss_max[1]
    assert sin_s_min > 0
    z1min = _dn_mul(eh_min << 1, sin_s_min)
    assert z1min > 0
    z1max = C.sqrt(C.add(C.sqr((0, rm1)), C.shift(C.mul((0, rmax), C.sqr((0, sin_s_max))), 2)))[1]
    l_z1min = C.max_abs(C.log((z1min, z1min)))
    l_z1max = C.max_abs(C.log((z1max, z1max)))
    l_abs = l_z1min if l_z1min > l_z1max else l_z1max
    lz1max = C.sqrt(C.add(C.sqr((0, l_abs)), C.sqr(C.PI)))[1]
    BF = 0; BG = 0
    inv_z1min = C.inv((z1min, z1min))[1]
    inv_wmin = C.inv((wmin, wmin))[1]
    rmax_ov_wmin = _up_mul(rmax, inv_wmin)
    rmax_ov_z1min = _up_mul(rmax, inv_z1min)
    z1p = ONE
    for j in range(m0 + 1):
      aj = ta_abs[j]
      BF += _up_mul(_up_mul(aj, z1p), lz1max)
      BG += _up_mul(_up_mul(aj, z1p), rmax_ov_z1min)
      if j >= 1:
        z1_prev = ONE if j == 1 else z1p_prev
        BG += _up_mul(_up_mul(aj * j, rmax), _up_mul(z1_prev, lz1max))
      z1p_prev = z1p
      z1p = _up_mul(z1p, z1max)
    for idx, a_iv in enumerate(osc_a):
      wa_hi = _up_mul(C.exp(C.mul(a_iv, lwmax))[1], e_pi_omg_hi)
      cc, cs = ca_osc_abs[idx]
      BF += _up_mul(cc, wa_hi + ONE) + _up_mul(cs, wa_hi)
      BG += _up_mul(cc + cs, _up_mul(rmax_ov_wmin, _up_mul(osc_hypot_hi[idx], wa_hi)))
    for idx, a_iv in enumerate(real_a):
      wa_hi = C.exp(C.mul(a_iv, lwmax))[1]
      c_hi = ca_real_abs[idx]
      BF += _up_mul(c_hi, wa_hi + ONE)
      BG += _up_mul(c_hi, _up_mul(a_iv[1], _up_mul(rmax_ov_wmin, wa_hi)))
    for idx, tv in enumerate(cpoles_c):
      c_hi = ca_cp_abs[idx]
      one_pt_lo = ONE + tv[0]
      gap = one_pt_lo - rmax if one_pt_lo > rmax else 0
      v2 = _dn_mul(gap, gap) + _dn_mul(one_pt_lo, smin2_4r)
      dmin = C.sqrt((v2, v2))[0]
      assert dmin > 0
      inv_d = C.inv((dmin, dmin))[1]
      BF += _up_mul(c_hi, _up_mul(wmax, inv_d) + cpoles_c0_hi[idx])
      BG += _up_mul(c_hi, _up_mul(rmax, _up_mul(tv[1], _up_mul(inv_d, inv_d))))
    ssmin2_4r = _dn_mul(rmin << 2, _dn_mul(sin_s_min, sin_s_min))
    for idx, tv in enumerate(tpoles_c):
      c_hi = ca_tp_abs[idx]
      one_pt_lo = ONE + tv[0]
      gap = one_pt_lo - rmax if one_pt_lo > rmax else 0
      v2 = _dn_mul(gap, gap) + _dn_mul(one_pt_lo, ssmin2_4r)
      dmin = C.sqrt((v2, v2))[0]
      assert dmin > 0
      inv_d = C.inv((dmin, dmin))[1]
      BF += _up_mul(c_hi, _up_mul(z1max, inv_d) + tpoles_c0_hi[idx])
      BG += _up_mul(c_hi, _up_mul(rmax, _up_mul(tv[1], _up_mul(inv_d, inv_d))))
    rk = ONE
    for k in range(1, d_a + 1):
      c_hi = ca_f_abs[k - 1]
      rk = _up_mul(rk, rmax)
      BF += _up_mul(c_hi, rk)
      BG += _up_mul(c_hi * k, rk)
    return BHm1, BD, BF, BG, rhomax
  BF = C.B + 32
  ONE_F = 1 << BF
  ONE2_F = 1 << (2 * BF)
  sh_fc = 32
  def _mid_F(iv):
    return ((iv[0] + iv[1]) << (sh_fc - 1))
  cp_pow_F = [_mid_F(v) for v in cp_pow]; cp_pole_F = [_mid_F(v) for v in cp_pole]
  poles_p_F = [_mid_F(v) for v in poles_p_c]; S_suf_F = [_mid_F(v) for v in S_suf_c]
  cp_prF = [((v[1] - v[0] + 1) << (sh_fc - 1)) for v in cp_pow]
  cp_olrF = [((v[1] - v[0] + 1) << (sh_fc - 1)) for v in cp_pole]
  pol_rF = [((v[1] - v[0] + 1) << (sh_fc - 1)) for v in poles_p_c]
  suf_rF = [((v[1] - v[0] + 1) << (sh_fc - 1)) for v in S_suf_c]
  def _umF(a, b): return -((-(a * b)) >> BF)
  def _udF(a, b): assert b > 0; return ((a << BF) + b - 1) // b
  def _eval_primal_H_point(s_cb):
    ia = (C.neg(s_cb[1]), s_cb[0]); z = C.cexp(ia); w = C.csub(((ONE, ONE), Z), z); lw = C.clog(w)
    wm1 = C.cexp((C.mul(mu1, lw[0]), C.mul(mu1, lw[1])))
    wm2 = C.cexp((C.mul(mu2, lw[0]), C.mul(mu2, lw[1])))
    wm3 = C.cexp((C.mul(mu3, lw[0]), C.mul(mu3, lw[1])))
    def _rF(cb): return (cb[0][1] - cb[0][0] + cb[1][1] - cb[1][0] + 1) << (sh_fc - 1)
    Rz = C.cabs(z)[1] << sh_fc; ez = _rF(z); Rw = C.cabs(w)[1] << sh_fc; ew = _rF(w)
    zr, zi = _mid_F(z[0]), _mid_F(z[1]); wr, wi = _mid_F(w[0]), _mid_F(w[1])
    def _cmF(Mx, ex, My, ey): return _umF(Mx + ex, ey) + _umF(My, ex) + 2
    def _pwF(cb, km):
      xr, xi = _mid_F(cb[0]), _mid_F(cb[1]); R = C.cabs(cb)[1] << sh_fc; e1 = _rF(cb)
      o = [(ONE_F, 0)]; eo = [(ONE_F, 0)]; cr, ci = ONE_F, 0; Mk, ek = ONE_F, 0
      for _ in range(km):
        cr, ci = (cr * xr - ci * xi) >> BF, (cr * xi + ci * xr) >> BF
        ek = _cmF(Mk, ek, R, e1); Mk = _umF(Mk, R); o.append((cr, ci)); eo.append((Mk, ek))
      return o, eo
    wp, wpe = _pwF(w, 8); m1p, m1pe = _pwF(wm1, 10); m2p, m2pe = _pwF(wm2, 3); m3p, m3pe = _pwF(wm3, 2)
    Hr = ONE_F; Hi = 0; eH = 0
    for idx, (n0, n1, n2, n3) in enumerate(exps_p):
      ar, ai = wp[n0]; Ma, ea = wpe[n0]
      for nk, mp, mpe in ((n1, m1p, m1pe), (n2, m2p, m2pe), (n3, m3p, m3pe)):
        if nk:
          br, bi = mp[nk]; Mb, eb_ = mpe[nk]
          ar, ai = (ar * br - ai * bi) >> BF, (ar * bi + ai * br) >> BF
          ea = _cmF(Ma, ea, Mb, eb_); Ma = _umF(Ma, Mb)
      cj = cp_pow_F[idx]; Hr += (cj * ar) >> BF; Hi += (cj * ai) >> BF
      ca = cp_pow_abs[idx] << sh_fc; ec = cp_prF[idx]
      eH += _umF(ca + ec, ea) + _umF(Ma, ec) + 2
    edi2 = 2 * _umF(Rw, ew) + _umF(ew, ew) + 1
    for idx, tv in enumerate(poles_p_F):
      dr = wr + tv; di = wi; d2 = (dr * dr + di * di) >> BF
      th = poles_p_c[idx][1] << sh_fc; et = pol_rF[idx]; drh = Rw + th; edr = ew + et
      ed2 = (2 * _umF(drh, edr) + _umF(edr, edr) + 1) + edi2
      assert d2 > 2 * ed2, "Pole denom too small"
      d2l = d2 - ed2; id2 = ONE2_F // d2; ti = (tv * id2) >> BF
      phr = ONE_F - ((ti * dr) >> BF); phi_ = (ti * di) >> BF
      cj = cp_pole_F[idx]; Hr += (cj * phr) >> BF; Hi += (cj * phi_) >> BF
      den = d2 * d2l; eid2 = (ed2 * ONE2_F + den - 1) // den + 1; id2h = _udF(ONE_F, d2l)
      eti = _umF(th + et, eid2) + _umF(id2h, et) + 1; tih = _umF(th, id2h)
      ephr = _umF(tih + eti, edr) + _umF(drh, eti) + 1
      ephi = _umF(tih + eti, ew) + _umF(Rw, eti) + 1
      ca = cp_pole_abs[idx] << sh_fc; ec = cp_olrF[idx]
      eH += _umF(ca + ec, ephr + ephi) + _umF(ONE_F + _umF(tih, drh + Rw), ec) + 2
    ar = 0; ai = 0; Mah = 0; Eah = 0; Rzh = Rz + ez
    for m in range(d_p - 1, -1, -1):
      ar, ai = ((ar * zr - ai * zi) >> BF) + S_suf_F[m], (ar * zi + ai * zr) >> BF
      ec = suf_rF[m]; Eah = _umF(Rzh, Eah) + _umF(Mah, ez) + ec + 2; Mah = _umF(Mah, Rz) + abs(S_suf_F[m]) + ec
    Hr += (wr * ar - wi * ai) >> BF; Hi += (wr * ai + wi * ar) >> BF
    eH += _cmF(Rw, ew, Mah, Eah)
    eC = -((-eH) >> sh_fc)
    assert eC < (ONE >> 24), f"Point eval error too large: {eC / ONE}"
    return ((Hr >> sh_fc) - eC, -((-Hr) >> sh_fc) + eC), ((Hi >> sh_fc) - eC, -((-Hi) >> sh_fc) + eC)
  def eval_point_real(s_iv):
    """Exact point CBox evaluation of primal H(e^{is}) on real s_iv (for contraction mesh)."""
    return _eval_primal_H_point((s_iv, Z)), None
  def _enclose_C_from_H(s_cb, Hp, Hm):
    """Given enclosures Hp, Hm with Re > 0, enclose C(s) = (e^{i*th0}*Hm + e^{-i*th0}*Hp) / (2*V)."""
    sHp = C.csqrt_rhp(Hp); sHm = C.csqrt_rhp(Hm)
    V = C.cmul(sHp, sHm)
    if C.cabs_sq(V)[0] <= (ONE >> 3):
      return None
    th0 = (C.div_int_pos(C.sub(C.PI, s_cb[0]), 6), C.div_int_pos(C.neg(s_cb[1]), 6))
    ep_t0 = C.cexp((C.neg(th0[1]), th0[0]))
    em_t0 = C.cexp((th0[1], C.neg(th0[0])))
    inv_2V = C.cinv(C.cmul_r(V, C.from_int(2)))
    return C.cmul(C.cadd(C.cmul(ep_t0, Hm), C.cmul(em_t0, Hp)), inv_2V)
  def certify_panel_ellipse(m_c, b_c):
    """Certify Bernstein ellipse E_4 around [m-b, m+b] via Joukowsky DFT on dE_4 + Cauchy strip
        bound on E_{11/2}, plus exact real-segment certification of Re(H), V, theta in (0,1).
        """
    aE = C.mul(b_c, C.from_rat(17, 8))
    bE = C.mul(b_c, C.from_rat(15, 8))
    xE_min = C.sub(m_c, aE)[0]
    xE_max = C.add(m_c, aE)[1]
    yE_max = bE[1]
    assert xE_min > 0 and xE_max < C.PI[0], "E_4 leaves strip (0, pi)"
    BHm1_E, BD_E, BF_E, BG_E, rhomax_E = _rect_bounds(xE_min, xE_max, yE_max, need_adj=True)
    sL = C.sub(m_c, b_c)[0]; sR = C.add(m_c, b_c)[1]
    if BHm1_E < (ONE // 64):
      delta_H = ONE - BHm1_E
      H_max = ONE + BHm1_E
      H_plus_ball = ((ONE - BHm1_E, ONE + BHm1_E), (-BHm1_E, BHm1_E))
      H_minus_ball = H_plus_ball
      C_box = _enclose_C_from_H(((xE_min, xE_max), (-yE_max, yE_max)), H_plus_ball, H_minus_ball)
      assert C_box is not None and C_box[0][0] > (ONE // 4), "Crest shortcut C check failed"
      delta_C = C_box[0][0]
      reH_min = delta_H; v_min = delta_H; v_max = H_max
    elif aE[1] < (ONE >> 30) and xE_min > C.HALF_PI[1]:
      rho_H = ONE >> 3
      BHm1_H, _ = _rect_bounds(xE_min - rho_H, xE_max + rho_H, yE_max + rho_H, need_adj=False)
      inv_rho = C.inv((rho_H, rho_H))[1]
      rs_E = C.sqrt(C.add(C.sqr(aE), C.sqr(bE)))[1]
      q_E = _up_mul(rs_E, inv_rho)
      assert q_E < (ONE >> 2)
      rad_E = _up_mul(BHm1_H, C.div((0, q_E), (ONE - q_E, ONE - q_E))[1])
      Hm_pt = _eval_primal_H_point((m_c, Z))
      H_plus_ball = ((Hm_pt[0][0] - rad_E, Hm_pt[0][1] + rad_E), (Hm_pt[1][0] - rad_E, Hm_pt[1][1] + rad_E))
      H_minus_ball = ((Hm_pt[0][0] - rad_E, Hm_pt[0][1] + rad_E), (-Hm_pt[1][1] - rad_E, -Hm_pt[1][0] + rad_E))
      delta_H = H_plus_ball[0][0]
      assert delta_H > (ONE * 6) // 10, f"Trough shortcut Re(H) too small: {delta_H/ONE}"
      H_max = C.cabs(H_plus_ball)[1]
      C_box = _enclose_C_from_H(((xE_min, xE_max), (-yE_max, yE_max)), H_plus_ball, H_minus_ball)
      assert C_box is not None and C_box[0][0] > (ONE // 4), "Trough shortcut C check failed"
      delta_C = C_box[0][0]
      reH_min = delta_H; v_min = delta_H; v_max = H_max
    else:
      a2 = C.mul(b_c, C.from_rat(125, 44))
      b2 = C.mul(b_c, C.from_rat(117, 44))
      x2_min = C.sub(m_c, a2)[0]
      x2_max = C.add(m_c, a2)[1]
      y2_max = b2[1]
      BHm1_2, _ = _rect_bounds(x2_min, x2_max, y2_max, need_adj=False)
      E_alias = _up_mul(BHm1_2, ALIAS_FAC_HI)
      vals = [None] * M_DFT
      for j in range(M_DFT):
        s_pt = (C.add(m_c, C.mul(aE, dft_cos[j])), C.mul(bE, dft_sin[j]))
        vals[j] = _eval_primal_H_point(s_pt)
      c0 = (Z, Z)
      for v in vals:
        c0 = C.cadd(c0, v)
      c0 = (C.div_int_pos(c0[0], M_DFT), C.div_int_pos(c0[1], M_DFT))
      sum_ck = 0
      for k in range(-K_DFT, K_DFT + 1):
        if k == 0: continue
        acc_k = (Z, Z)
        for j in range(M_DFT):
          idx = (j * k) % M_DFT
          ej = (dft_cos[idx], C.neg(dft_sin[idx]))
          acc_k = C.cadd(acc_k, C.cmul(vals[j], ej))
        ck = (C.div_int_pos(acc_k[0], M_DFT), C.div_int_pos(acc_k[1], M_DFT))
        sum_ck += C.cabs(ck)[1]
      R_ball = sum_ck + E_alias
      H_plus_ball = ((c0[0][0] - R_ball, c0[0][1] + R_ball), (c0[1][0] - R_ball, c0[1][1] + R_ball))
      H_minus_ball = ((c0[0][0] - R_ball, c0[0][1] + R_ball), (-c0[1][1] - R_ball, -c0[1][0] + R_ball))
      delta_H = H_plus_ball[0][0]
      assert delta_H > (ONE * 6) // 10, f"Joukowsky DFT Re(H) <= 0.60: {delta_H/ONE} (R_ball={R_ball/ONE})"
      H_max = C.cabs(H_plus_ball)[1]
      C_box = _enclose_C_from_H(((xE_min, xE_max), (-yE_max, yE_max)), H_plus_ball, H_minus_ball)
      assert C_box is not None and C_box[0][0] > (ONE // 4), f"Joukowsky DFT Re(C) <= 0.25"
      delta_C = C_box[0][0]
      reH_min = delta_H; v_min = delta_H; v_max = H_max
    eyh_E = C.exp((yE_max >> 1, (yE_max + 1) >> 1))
    cosh_yh = C.shift(C.add(eyh_E, C.inv(eyh_E)), -1)[1]
    sin_max_E = (rhomax_E + 1) >> 1
    e_y6 = C.exp(C.div_int_pos((yE_max, yE_max), 6))[1]
    inv_dH = C.inv((delta_H, delta_H))[1]
    inv_dC = C.inv((delta_C, delta_C))[1]
    H2 = _up_mul(H_max, H_max)
    H3 = _up_mul(H2, H_max)
    H4 = _up_mul(H2, H2)
    M_R = _up_mul(cosh_yh, H4) + 3 * _up_mul(H3, BD_E) + 2 * _up_mul(e_y6, H_max)
    M_Jp = _up_mul(M_R, inv_dH)
    M_p = _up_mul(BF_E, inv_dC)
    M_pJp = _up_mul(M_p, M_Jp)
    M_S = _up_mul(_up_mul(e_y6, H_max), inv_dH)
    M_I0 = _up_mul(sin_max_E, H3)
    M_I0Cp = ((_up_mul(M_I0, M_S) + 5) // 6) + ((_up_mul(_up_mul(H3, M_S), _up_mul(BD_E, inv_dH)) + 1) >> 1)
    b_pi_hi = C.inv(C.mul_int(C.PI, 3))[1]
    M_adj = _up_mul(_up_mul(M_I0, BG_E) + _up_mul(M_p, M_I0Cp), inv_dC) + ((BF_E + 2) // 3) + b_pi_hi
    return {
      "M_R": M_R, "M_adj": M_adj, "M_pJp": M_pJp, "M_p": M_p, "BD_E": BD_E,
      "BF_E": BF_E, "BG_E": BG_E, "delta_C": delta_C,
      "reH_min": reH_min, "v_min": v_min, "v_max": v_max, "BHm1_E": BHm1_E,
    }
  def certify_panel_theta(sL_lo, sR_hi, v_min_C, sup_D_C, BHm1_E):
    """Certify 0 < theta(s) < 1 and enclose sin(theta), cos(theta) on [sL_lo, sR_hi]
        using the ALREADY certified exact sup |D(s)| <= sup_D_C (zero circularity!).
        """
    if BHm1_E < (ONE // 64):
      th0_iv = C.div_int_pos(C.sub(C.PI, (sL_lo, sR_hi)), 6)
      arg_max = C.atan(C.div((0, BHm1_E), (ONE - BHm1_E, ONE - BHm1_E)))[1]
      ti = (th0_iv[0] - arg_max, th0_iv[1] + arg_max)
      assert ti[0] > 0 and ti[1] < ONE
      sn_t, cs_t = C.sincos(ti)
      return ti[0], ti[1], sn_t, cs_t
    sn_L, _ = C.sincos((sL_lo >> 1, (sL_lo + 1) >> 1))
    sn_R, _ = C.sincos((sR_hi >> 1, (sR_hi + 1) >> 1))
    rho_min = (sn_L[0] if sn_L[0] < sn_R[0] else sn_R[0]) << 1
    dth_max = C.from_rat(1, 6)[1] + C.div((0, sup_D_C), (_dn_mul(rho_min, v_min_C), _dn_mul(rho_min, v_min_C)))[1]
    th_lo = ONE << 10; th_hi = 0
    S_lo = ONE << 10; S_hi = -(ONE << 10); C_lo = ONE << 10; C_hi = -(ONE << 10)
    rstack = [(sL_lo + ((sR_hi - sL_lo) * k) // 4, sL_lo + ((sR_hi - sL_lo) * (k + 1)) // 4, 0) for k in range(4)]
    while rstack:
      a0, a1, dep = rstack.pop()
      ms = (a0 + a1) >> 1; ds = max(a1 - ms, ms - a0)
      H_sub = _eval_primal_H_point(((ms, ms), Z))
      tm = C.sub(C.div_int_pos(C.sub(C.PI, (ms, ms)), 6), C.atan(C.div(H_sub[1], H_sub[0])))
      vt = _up_mul(dth_max, ds)
      ti = (tm[0] - vt, tm[1] + vt)
      if ti[0] > 0 and ti[1] < ONE:
        sn_t, cs_t = C.sincos(ti)
        if ti[0] < th_lo: th_lo = ti[0]
        if ti[1] > th_hi: th_hi = ti[1]
        if sn_t[0] < S_lo: S_lo = sn_t[0]
        if sn_t[1] > S_hi: S_hi = sn_t[1]
        if cs_t[0] < C_lo: C_lo = cs_t[0]
        if cs_t[1] > C_hi: C_hi = cs_t[1]
      else:
        assert dep < 6, f"Panel theta outside (0,1): {ti[0]/ONE}, {ti[1]/ONE}"
        am = (a0 + a1) >> 1
        rstack.append((a0, am, dep + 1))
        rstack.append((am, a1, dep + 1))
    return th_lo, th_hi, (S_lo, S_hi), (C_lo, C_hi)
  return certify_panel_ellipse, eval_point_real, certify_panel_theta
# 7. PANEL CHEBYSHEV CERTIFICATION & FEJER-1 SIGNED QUADRATURE
def make_cheb_tables(H, N):
  """Precompute for Chebyshev-Gauss order N:
      - cos_u_hi[j]: Box in H for cos(u_j), u_j = (2j+1)*pi/(2N)
      - C_rows[k][j]: integer within +-1 of 2^96 * cos(k * u_j), k = 1..N-1
      - fejer_w[j]: positive Box in H for Fejer-1 weight w_j (assert w_j.lo > 0!)
    """
  B = H.B; ONE = H.ONE
  cos_ang = [None] * (2 * N + 1)
  for r in range(2 * N + 1):
    ang = H.div_int_pos(H.mul_int(H.PI, r), 2 * N)
    _, cs = H.sincos(ang)
    cos_ang[r] = cs
  def cos_idx(r):
    r = r % (4 * N)
    if r > 2 * N: r = 4 * N - r
    return cos_ang[r]
  cos_u = [cos_idx(2 * j + 1) for j in range(N)]
  # 96-bit integer cosine rows for curvature bound
  C_rows = []
  sh96 = B - 96
  for k in range(1, N):
    row = []
    for j in range(N):
      iv = cos_idx(k * (2 * j + 1))
      lo96 = iv[0] >> sh96; hi96 = -((-iv[1]) >> sh96)
      mid96 = (lo96 + hi96) >> 1
      assert abs(mid96 - lo96) <= 1 and abs(hi96 - mid96) <= 1
      row.append(mid96)
    C_rows.append(row)
  fejer_w = []
  for j in range(N):
    acc = (ONE, ONE)
    for m in range(1, (N - 1) // 2 + 1):
      c2m = cos_idx(2 * m * (2 * j + 1))
      term = H.div_int_pos(H.shift(c2m, 1), 4 * m * m - 1)
      acc = H.sub(acc, term)
    wj = H.div_int_pos(H.shift(acc, 1), N)
    assert wj[0] > 0, f"Fejer weight {j} not positive!"
    fejer_w.append(wj)
  return cos_u, C_rows, fejer_w
def cheb_peak_upper(Y_list, C_rows, B_val, H):
  """Exact upper bound (int at scale H.B) on sup |p_N(u)| for exact cosine interpolant
    of signed integer samples Y_j (representing Y_j / 2^B_val).
    Uses sup|p_N| <= max|y_j| + (10 / (8 N^2)) * sum_{k=1}^{N-1} k^2 |c_k|.
    """
  N = len(Y_list)
  abs_Y = [abs(y) for y in Y_list]
  max_Y = max(abs_Y)
  sum_abs_Y = sum(abs_Y)
  B_curv_num = 0
  for k_idx, row in enumerate(C_rows):
    k = k_idx + 1
    dot = 0
    for y, c in zip(Y_list, row):
      dot += y * c
    ck_num = abs(dot) + sum_abs_Y
    B_curv_num += (k * k) * ck_num
  sh1 = H.B - B_val
  m_h = (max_Y << sh1) if sh1 >= 0 else ((max_Y + (1 << (-sh1)) - 1) >> (-sh1))
  sh2 = B_val + 96 - H.B
  num = 5 * B_curv_num
  den = 2 * N * N * N
  if sh2 >= 0:
    den <<= sh2
  else:
    num <<= (-sh2)
  curv_h = (num + den - 1) // den
  return m_h + curv_h
# 8. WEIGHTED s^(7/8) KERNEL CONTRACTION & KOBAYASHI UNIQUENESS
def verify_contraction(H, C, eval_point_real, eps_global, crest_S_iv, crest_C_iv,
           panel_D_list, global_v_min):
  """Certify ||D Psi(f_bar)||_X < 0.90, defect factor, I_*/s > 1/6, Banach contraction ball r,
    and Kobayashi (2010) global uniqueness.
    """
  B = H.B; ONE = H.ONE
  # --- Part A: Crest rows s <= s_c = pi / 1024 ---
  sc = H.shift(H.PI, -10)
  s16, c16 = H.sincos(H.shift(H.PI, -4))
  M_mass = H.shift(H.div(s16, c16), 3)
  M_L = H.div_int_pos(M_mass, 3)
  assert M_L[1] * 1000 < 531 * ONE
  z_star = H.inv(H.sqrt(H.from_int(2)))
  z_98 = H.exp(H.mul(H.from_rat(9, 8), H.log(z_star)))
  t_model = H.add(
    H.div(M_mass, H.mul_int(H.SQRT3, 9)),
    H.mul(H.div(H.shift(z_98, 2), H.mul(H.SQRT3, H.PI)),
       H.add(H.mul(H.from_rat(4, 9), H.LOG2), H.from_rat(64, 81)))
  )
  sh_ch = B - C.B
  S_c = (crest_S_iv[0] << sh_ch, crest_S_iv[1] << sh_ch)
  C_c = (crest_C_iv[0] << sh_ch, crest_C_iv[1] << sh_ch)
  assert S_c[0] * 100 > 48 * ONE and S_c[1] * 100 < 52 * ONE, "Crest S outside (0.48, 0.52)"
  r1 = H.abs(H.sub(H.div(C_c, H.mul(H.SQRT3, S_c)), (ONE, ONE)))
  r2 = H.abs(H.sub(H.div(H.mul(S_c, C_c), H.mul(H.SQRT3, H.sqr(S_c))), (ONE, ONE)))
  t_coeff = H.mul(H.add(r1, H.mul(H.from_rat(8, 9), r2)), H.div(M_mass, H.SQRT3))
  y_k = H.shift(H.add(H.PI, sc), -1)
  sy, cy = H.sincos(y_k)
  K_ker = H.div(H.sub(H.inv(y_k), H.div(cy, sy)), y_k)
  sc_78 = H.exp(H.mul(H.from_rat(7, 8), H.log(sc)))
  pi_18 = H.exp(H.mul(H.from_rat(1, 8), H.log(H.PI)))
  t_ker = H.div(H.mul(H.shift(K_ker, 1), H.mul(sc_78, pi_18)), H.mul_int(H.SQRT3, 3))
  crest_row_hi = H.add(H.add(t_model, t_coeff), t_ker)[1]
  assert crest_row_hi * 100 < 85 * ONE, f"Crest row bound >= 0.85: {crest_row_hi / ONE}"
  # --- Part B: 641-cell dyadic mesh on x = s/pi in [0, 1] at 64-bit precision L = 2^64 ---
  LB = 64; L1 = 1 << LB; L2 = 1 << (2 * LB)
  X_SHIFT = 25
  edges = [0, 1 << (X_SHIFT - 20)]
  for k in range(20, 0, -1):
    step = 1 << (X_SHIFT - k - 5)
    base = 1 << (X_SHIFT - k)
    for j in range(1, 33):
      edges.append(base + j * step)
  N_CELLS = len(edges) - 1
  assert N_CELLS == 641 and edges[-1] == (1 << X_SHIFT)
  FIRST_ROW = 1 + 10 * 32
  assert edges[FIRST_ROW] == (1 << (X_SHIFT - 10))
  sh_hl = B - LB
  def h_to_l(iv):
    return (iv[0] >> sh_hl, -((-iv[1]) >> sh_hl))
  PI_L = h_to_l(H.PI)
  LOG2_L = h_to_l(H.LOG2)
  def l_mul(a, b):
    p1 = a[0] * b[0]; p2 = a[0] * b[1]; p3 = a[1] * b[0]; p4 = a[1] * b[1]
    return (min(p1, p2, p3, p4) >> LB, -((-max(p1, p2, p3, p4)) >> LB))
  def l_inv(a):
    assert a[0] > 0
    return (L2 // a[1], (L2 + a[0] - 1) // a[0])
  def l_div(a, b):
    return l_mul(a, l_inv(b))
  def l_sqrt(a):
    assert a[0] >= 0
    lo = isqrt(a[0] << LB)
    h = isqrt(a[1] << LB)
    return (lo, h if h * h == (a[1] << LB) else h + 1)
  x_18 = [(0, 0)]
  x_78_hi = [0]
  x_m78_hi = [0]
  for idx in range(1, N_CELLS + 1):
    xe = edges[idx] << (LB - X_SHIFT)
    r = l_sqrt(l_sqrt(l_sqrt((xe, xe))))
    x_18.append(r)
    x_78_hi.append((xe * L1 + r[0] - 1) // r[0])
    x_m78_hi.append(((r[1] << LB) + xe - 1) // xe)
  W_col = [8 * (x_18[j + 1][1] - x_18[j][0]) for j in range(N_CELLS)]
  H_w = [(edges[j + 1] - edges[j]) << (LB - X_SHIFT) for j in range(N_CELLS)]
  T_ed = [(0, 0)]
  for idx in range(1, N_CELLS):
    ang = H.shift(H.mul_int(H.PI, edges[idx]), -(X_SHIFT + 1))
    sn, cs = H.sincos(ang)
    T_ed.append(h_to_l(H.div(sn, cs)))
  T_ed.append(None)
  LOG_TAB_L = [h_to_l(H.log(H.from_rat(64 + m, 64))) for m in range(65)]
  def log_ratio_L(num, den):
    """Return (lo, hi) at scale L1 enclosing log(num / den) for integers num > den > 0."""
    k = num.bit_length() - den.bit_length()
    if (den << k) > num:
      k -= 1
    elif (den << (k + 1)) <= num:
      k += 1
    d2 = den << k
    r = ((num << 7) + d2) // (d2 << 1)
    if r < 64: r = 64
    elif r > 128: r = 128
    a = num << 6; b = r * d2
    neg_y = a < b
    yn = (b - a) if neg_y else (a - b)
    yd = a + b
    yl = (yn << LB) // yd
    yh = yl + 1
    y2l = (yl * yl) >> LB
    y2h = ((yh * yh) >> LB) + 1
    p3l = (yl * y2l) >> LB; p3h = ((yh * y2h) >> LB) + 1
    p5l = (p3l * y2l) >> LB; p5h = ((p3h * y2h) >> LB) + 1
    p7l = (p5l * y2l) >> LB; p7h = ((p5h * y2h) >> LB) + 1
    s_lo = yl + p3l // 3 + p5l // 5 + p7l // 7
    s_hi = yh + (p3h + 2) // 3 + (p5h + 4) // 5 + (p7h + 6) // 7 + 2
    tl, th = LOG_TAB_L[r - 64]
    if neg_y:
      return (k * LOG2_L[0] + tl - (s_hi << 1), k * LOG2_L[1] + th - (s_lo << 1))
    return (k * LOG2_L[0] + tl + (s_lo << 1), k * LOG2_L[1] + th + (s_hi << 1))
  # --- Enclose C, S, i = I_*/pi, a = C/(3i), b = S/(3i^2), and defect factor on all 1281 cells ---
  v_min_H = (global_v_min << sh_ch, global_v_min << sh_ch)
  c_J = H.div(H.from_rat(8, 9), v_min_H)
  pi_18_H = H.exp(H.mul(H.from_rat(1, 8), H.log(H.PI)))
  J_s_max = H.mul(c_J, H.mul((0, eps_global), pi_18_H))[1]
  Jp_max = H.div(H.mul((0, eps_global), pi_18_H), v_min_H)[1]
  assert J_s_max < (ONE >> 85) and Jp_max < (ONE >> 85), "eps too large for 2^-85 slack!"
  slack_L = 1
  def local_D_max(sL_iv, sR_iv):
    """Rigorous upper bound on |D(s)| over [sL_iv[0], sR_iv[1]] from covering panel_D_list."""
    dmx = 0
    for pL, pR, pD in panel_D_list:
      if pR >= sL_iv[0] and pL <= sR_iv[1]:
        if pD > dmx: dmx = pD
    assert dmx > 0
    return dmx
  e_cr = H.from_rat(95, 100)
  def_cr = H.div(H.add(H.div(H.mul(H.add(H.shift(S_c, 1), (0, ONE >> 85)), c_J), e_cr), H.inv(v_min_H)),
         H.sub(e_cr, (0, ONE >> 85)))
  max_df_L = h_to_l(def_cr)[1]
  assert max_df_L < (5 * L1), f"Crest defect factor >= 5: {max_df_L / L1}"
  cell_C = [(0, L1)]
  cell_a = [None]
  cell_b = [None]
  sh_cl = C.B - LB
  for idx in range(1, N_CELLS):
    xL = edges[idx]; xR = edges[idx + 1]
    s_mid = C.shift(C.mul_int(C.PI, xL + xR), -(X_SHIFT + 1))
    s_L = C.shift(C.mul_int(C.PI, xL), -X_SHIFT)
    s_R = C.shift(C.mul_int(C.PI, xR), -X_SHIFT)
    delta_s = C.shift(C.mul_int(C.PI, xR - xL), -(X_SHIFT + 1))[1]
    sn_L, _ = C.sincos(C.shift(s_L, -1))
    rho_L = C.shift(sn_L, 1)[0]
    assert rho_L > 0
    Hm_c, _ = eval_point_real(s_mid)
    D_loc = local_D_max(s_L, s_R)
    var_H = C.div((0, -((-(D_loc * delta_s)) >> C.B)), (rho_L, rho_L))[1]
    reH_c = (Hm_c[0][0] - var_H, Hm_c[0][1] + var_H)
    imH_c = (Hm_c[1][0] - var_H, Hm_c[1][1] + var_H)
    assert reH_c[0] > (C.ONE * 7) // 10
    V_c = C.cabs((reH_c, imH_c))
    th0_m = C.div_int_pos(C.sub(C.PI, s_mid), 6)
    argH_m = C.atan(C.div(Hm_c[1], Hm_c[0]))
    th_m = C.sub(th0_m, argH_m)
    var_th = C.div_int_pos((0, delta_s), 6)[1] + C.div((0, var_H), (reH_c[0], reH_c[0]))[1]
    th_c = (th_m[0] - var_th, th_m[1] + var_th)
    sn_c, cs_c = C.sincos(th_c)
    sn_R, _ = C.sincos(C.shift(s_R, -1))
    sin_h_c = (sn_L[0], sn_R[1])
    V3_c = C.mul(C.sqr(V_c), V_c)
    i_c = C.div(C.mul(sin_h_c, V3_c), C.PI)
    i_L = (i_c[0] >> sh_cl) - slack_L
    i_H = -((-i_c[1]) >> sh_cl) + slack_L
    assert i_L > 0
    xR_L = xR << (LB - X_SHIFT)
    e_lo = ((2 * i_L) << LB) // xR_L - slack_L
    assert e_lo * 3 > L1, f"I_*/s <= 1/6 at cell {idx}"
    S_hi_L = -((-sn_c[1]) >> sh_cl)
    v0_L = V_c[0] >> sh_cl
    cJ_hi_L = h_to_l(c_J)[1]
    num1 = l_div(l_mul((0, 2 * S_hi_L + slack_L), (0, cJ_hi_L)), (e_lo, e_lo))[1]
    num2 = l_inv((v0_L, v0_L))[1]
    df_hi = l_div((0, num1 + num2), (e_lo - slack_L, e_lo - slack_L))[1]
    if df_hi > max_df_L:
      max_df_L = df_hi
    assert df_hi < (5 * L1), f"Defect factor >= 5 at cell {idx}: {df_hi / L1}"
    C_L = (cs_c[0] >> sh_cl, -((-cs_c[1]) >> sh_cl))
    S_L = (sn_c[0] >> sh_cl, -((-sn_c[1]) >> sh_cl))
    cell_C.append(C_L)
    i_iv = (i_L, i_H)
    a_iv = l_div(C_L, (3 * i_L, 3 * i_H))
    i2_iv = l_mul(i_iv, i_iv)
    b_iv = l_div(S_L, (3 * i2_iv[0], 3 * i2_iv[1]))
    cell_a.append(a_iv)
    cell_b.append(b_iv)
  # --- Row-by-row accumulation of weighted absolute row integrals (rows i = FIRST_ROW .. N_CELLS - 1) ---
  m_lo = [0] * N_CELLS
  m_hi = [0] * N_CELLS
  inv_PI_L = l_inv(PI_L)
  def far_g(i, j):
    """Enclose g(x, y) = (1/pi)*log((T+U)/|T-U|) on non-touching rectangle cell i x cell j."""
    if i < j:
      Tl = T_ed[i + 1]; Ul = T_ed[j]
      g_hi = l_mul(inv_PI_L, log_ratio_L(Tl[1] + Ul[0], Ul[0] - Tl[1]))[1]
      if i == 0 or j + 1 == N_CELLS:
        g_lo = 0
      else:
        Tf = T_ed[i]; Uf = T_ed[j + 1]
        g_lo = l_mul(inv_PI_L, log_ratio_L(Tf[0] + Uf[1], Uf[1] - Tf[0]))[0]
    else:
      Tl = T_ed[i]; Ul = T_ed[j + 1]
      g_hi = l_mul(inv_PI_L, log_ratio_L(Tl[0] + Ul[1], Tl[0] - Ul[1]))[1]
      if j == 0 or i + 1 == N_CELLS:
        g_lo = 0
      else:
        Tf = T_ed[i + 1]; Uf = T_ed[j]
        g_lo = l_mul(inv_PI_L, log_ratio_L(Tf[1] + Uf[0], Tf[1] - Uf[0]))[0]
    return g_lo, g_hi
  def near_int(i, j, width_L):
    """Upper bound at scale L2 (width * g) on int_{cell} g(x, y) over diagonal or adjacent cell of width_L."""
    X1 = 1 << X_SHIFT
    A_raw = min(X1, 2 * (edges[i + 1] + edges[j + 1]), 2 * (2 * X1 - edges[i] - edges[j]))
    A_L = A_raw << (LB - X_SHIFT)
    if 2 * A_L > width_L:
      lg = log_ratio_L(2 * A_L, width_L)[1]
    else:
      lg = 0
    fac = l_mul(inv_PI_L, (0, L1 + lg))[1]
    return width_L * fac
  max_row_L = 0
  for i in range(N_CELLS):
    hi_w = H_w[i]
    Ci_lo, Ci_hi = cell_C[i]
    if i >= FIRST_ROW:
      a_lo, a_hi = cell_a[i]
      b_lo, b_hi = cell_b[i]
      row_sum_L3 = 0
    for j in range(N_CELLS):
      m_prev_lo = m_lo[j]
      if abs(i - j) <= 1:
        ni_x = near_int(i, j, hi_w)
        m_hi[j] += (Ci_hi * ni_x + L1 - 1) >> LB
        if i >= FIRST_ROW:
          ni_y = near_int(i, j, H_w[j])
          t1 = ((a_hi * x_m78_hi[j] + L1 - 1) >> LB) * ni_y
          t2 = ((b_hi * m_hi[j] + L1 - 1) >> LB) * W_col[j]
          row_sum_L3 += t1 + t2
      else:
        g_lo, g_hi = far_g(i, j)
        m_lo[j] += ((Ci_lo * hi_w) >> LB) * g_lo
        m_hi[j] += (((Ci_hi * hi_w) + L1 - 1) >> LB) * g_hi
        if i >= FIRST_ROW:
          bm_lo = (b_lo * m_prev_lo) >> LB
          bm_hi = (b_hi * m_hi[j] + L1 - 1) >> LB
          d1 = a_hi * g_hi - bm_lo
          d2 = bm_hi - a_lo * g_lo
          mx_d = d1 if d1 > d2 else d2
          if mx_d > 0:
            row_sum_L3 += mx_d * W_col[j]
    if i >= FIRST_ROW:
      row_val_L = (row_sum_L3 * x_78_hi[i + 1] + (1 << (3 * LB)) - 1) >> (3 * LB)
      if row_val_L > max_row_L:
        max_row_L = row_val_L
      assert row_val_L * 100 < 92 * L1, f"Row {i} contraction bound >= 0.92: {row_val_L / L1}"
  k0_hi = max(crest_row_hi, max_row_L << sh_hl)
  assert k0_hi * 100 < 92 * ONE, f"Contraction norm >= 0.92: {k0_hi / ONE}"
  max_df_H = max_df_L << sh_hl
  denom_r = ONE - k0_hi - (ONE // 100)
  assert denom_r > 0
  r_fac_hi = H.div((0, max_df_H), (denom_r, denom_r))[1]
  r_hi = H.mul((0, r_fac_hi), (0, eps_global))[1]
  k_contr = k0_hi + 500 * r_hi
  assert k_contr < ONE, "Contraction constant >= 1"
  lhs_ball = H.mul((0, max_df_H), (0, eps_global))[1] + H.mul((0, k_contr), (0, r_hi))[1]
  assert lhs_ball <= r_hi, "Ball invariance failed"
  return r_hi, max_row_L / L1, crest_row_hi / ONE
# 9. MAIN VERIFICATION PIPELINE
def format_outward_decimal(lo_int, hi_int, B, digits):
  """Round [lo_int / 2^B, hi_int / 2^B] outward to exact decimal strings with `digits` places."""
  scale = 10 ** digits
  lo_dec = (lo_int * scale) >> B
  hi_dec = -((-(hi_int * scale)) >> B)
  assert lo_dec <= hi_dec
  def fmt(v):
    sign = "-" if v < 0 else ""
    av = abs(v)
    q, r = divmod(av, scale)
    return f"{sign}{q}.{r:0{digits}d}"
  return fmt(lo_dec), fmt(hi_dec)
def main():
  H = make_ctx(PBOX)
  C = make_ctx(CBOX)
  B = H.B; ONE = H.ONE
  mu1_H = H.from_dyadic(MU1_INT, Q_EXP)
  mu2_H = H.from_dyadic(MU2_INT, Q_EXP)
  mu3_H = H.from_dyadic(MU3_INT, Q_EXP)
  omg_H = H.from_dyadic(OMG_INT, Q_EXP)
  mu_H = (mu1_H, mu2_H, mu3_H)
  mu_C = (C.from_dyadic(MU1_INT, Q_EXP), C.from_dyadic(MU2_INT, Q_EXP), C.from_dyadic(MU3_INT, Q_EXP))
  omg_C = C.from_dyadic(OMG_INT, Q_EXP)
  poles_p = make_dyadic_poles(P_P, S_P, TMAX_P[0], TMAX_P[1])
  cpoles = make_dyadic_poles(P_C, S_C, TMAX_C[0], TMAX_C[1])
  tpoles = make_dyadic_poles(P_T, S_T, TMAX_T[0], TMAX_T[1])
  c_p_raw = unpack_b85(CP_B85)
  c_a_raw = unpack_b85(CA_B85)
  ta_raw = unpack_b85(TA_B85)
  assert len(c_p_raw) == len(EXPS_P) + P_P + D_P
  assert len(c_a_raw) == 2 * len(ALPHAS_OSC) + len(ALPHAS_REAL) + P_C + P_T + D_A
  assert len(ta_raw) == M0 + 1
  c_p_H = [H.from_dyadic(v, Q_CP) for v in c_p_raw]
  c_a_H = [H.from_dyadic(v, Q_CA) for v in c_a_raw]
  ta_H = [H.from_dyadic(v, Q_TA) for v in ta_raw]
  c_p_C = [C.from_dyadic(v, Q_CP) for v in c_p_raw]
  c_a_C = [C.from_dyadic(v, Q_CA) for v in c_a_raw]
  ta_C = [C.from_dyadic(v, Q_TA) for v in ta_raw]
  H0 = (ONE, ONE); Hm = (ONE, ONE)
  col = 0
  for n0, n1, n2, n3 in EXPS_P:
    cj = c_p_H[col]; col += 1
    a_iv = H.add(H.add(H.from_int(n0), H.mul_int(mu1_H, n1)),
          H.add(H.mul_int(mu2_H, n2), H.mul_int(mu3_H, n3)))
    H0 = H.add(H0, cj)
    Hm = H.add(Hm, H.mul(cj, H.exp(H.mul(a_iv, H.LOG2))))
  for man, sh in poles_p:
    cj = c_p_H[col]; col += 1
    tv = H.from_dyadic(man, sh)
    H0 = H.add(H0, H.div(cj, H.add((ONE, ONE), tv)))
    Hm = H.add(Hm, H.div(H.shift(cj, 1), H.add(H.from_int(2), tv)))
  for k in range(1, D_P + 1):
    cj = c_p_H[col]; col += 1
    H0 = H.add(H0, cj)
    if k & 1:
      Hm = H.add(Hm, H.shift(cj, 1))
  assert H0[0] > 0 and Hm[0] > 0
  I0_pi = H.mul(H.sqr(Hm), Hm)
  S_nom = H.div(H.mul(H.mul_int(H.CBRT4, 3), H.mul(H.sqr(Hm), H0)), H.shift(H.PI, 3))
  Delta_bc = H.max_abs(H.sub(H.neg(H.mul(H.HALF_PI, H.mul(ta_H[0], I0_pi))), H.from_rat(2, 3)))
  # 3. Certify omitted crest cap [0, s0], s0 = pi * 2^(-J_CREST)
  s0_H = H.shift(H.PI, -J_CREST)
  crest_res = verify_crest_cap(
    H, s0_H, mu_H, omg_H, EXPS_P, poles_p, D_P, c_p_H,
    M0, ta_H, ALPHAS_OSC, ALPHAS_REAL, cpoles, tpoles, D_A, c_a_H,
    A_CUT_NUM, A_CUT_DEN
  )
  sig0_H = H.shift(H.PI, -J_TROUGH)
  trough_res = verify_trough_cap(
    H, sig0_H, mu_H, omg_H, EXPS_P, poles_p, D_P, c_p_H,
    M0, ta_H, ALPHAS_OSC, ALPHAS_REAL, cpoles, tpoles, D_A, c_a_H,
    D_TROUGH
  )
  panels = []
  for k in range(J_CREST, 4, -1):
    n_ord = N_CHEB_OCT if k >= 12 else N_CHEB_TOP
    panels.append((1, 2, k, n_ord))
  for j in range(2, 30):
    panels.append((j, j + 1, 5, N_CHEB_TOP))
  for k in range(5, J_TROUGH + 1):
    n_ord = N_CHEB_OCT if k >= 12 else N_CHEB_TOP
    panels.append(((1 << k) - 2, (1 << k) - 1, k, n_ord))
  assert panels[0][0] == 1 and panels[0][2] == J_CREST
  for a, b_p in zip(panels[:-1], panels[1:]):
    assert a[1] * (1 << b_p[2]) == b_p[0] * (1 << a[2]), "Panel tiling gap!"
  assert panels[-1][1] == (1 << J_TROUGH) - 1 and panels[-1][2] == J_TROUGH
  cheb_cache = {}
  for n_ord in sorted({p[3] for p in panels}):
    cheb_cache[n_ord] = make_cheb_tables(H, n_ord)
  certify_panel_ellipse, eval_point_real, certify_panel_theta = prepare_cbox_helpers(
    C, mu_C, omg_C, EXPS_P, poles_p, D_P, c_p_C,
    M0, ta_C, ALPHAS_OSC, ALPHAS_REAL, cpoles, tpoles, D_A, c_a_C
  )
  ONE_P = 1 << BP; ONE2_P = 1 << (2 * BP)
  ONE_A = 1 << BA; ONE2_A = 1 << (2 * BA)
  PI_P = (H.PI[0] + H.PI[1]) >> (B - BP + 1)
  HPI_P = PI_P >> 1
  LOG2_P = (H.LOG2[0] + H.LOG2[1]) >> (B - BP + 1)
  PI_A = (H.PI[0] + H.PI[1]) >> (B - BA + 1)
  HPI_A = PI_A >> 1
  LOG2_A = (H.LOG2[0] + H.LOG2[1]) >> (B - BA + 1)
  MU1_P = MU1_INT << (BP - Q_EXP) if BP >= Q_EXP else MU1_INT >> (Q_EXP - BP)
  MU2_P = MU2_INT << (BP - Q_EXP) if BP >= Q_EXP else MU2_INT >> (Q_EXP - BP)
  MU3_P = MU3_INT << (BP - Q_EXP) if BP >= Q_EXP else MU3_INT >> (Q_EXP - BP)
  MU1_A = MU1_INT << (BA - Q_EXP) if BA >= Q_EXP else MU1_INT >> (Q_EXP - BA)
  MU2_A = MU2_INT << (BA - Q_EXP) if BA >= Q_EXP else MU2_INT >> (Q_EXP - BA)
  MU3_A = MU3_INT << (BA - Q_EXP) if BA >= Q_EXP else MU3_INT >> (Q_EXP - BA)
  OMG_A = OMG_INT << (BA - Q_EXP) if BA >= Q_EXP else OMG_INT >> (Q_EXP - BA)
  INV3_A = ONE_A // 3
  B_PI_A = ONE2_A // (3 * PI_A)
  off_p_pol = len(EXPS_P) + P_P
  cp_pow_P = [c_p_raw[j] << (BP - Q_CP) for j in range(len(EXPS_P))]
  cp_exp_a_P = [((n0 << BP) + n1 * MU1_P + n2 * MU2_P + n3 * MU3_P) for n0, n1, n2, n3 in EXPS_P]
  cp_four_raw = c_p_raw[off_p_pol:]
  S_suf_P = [0] * D_P
  acc_s = 0
  for m in range(D_P - 1, -1, -1):
    acc_s += cp_four_raw[m]
    S_suf_P[m] = acc_s << (BP - Q_CP)
  kd_P = [0] + [(k * cp_four_raw[k - 1]) << (BP - Q_CP) for k in range(1, D_P + 1)]
  def to_ba(v, q):
    return (v << (BA - q)) if BA >= q else (v >> (q - BA))
  ta_A = [to_ba(v, Q_TA) for v in ta_raw]
  ca_osc_A = [to_ba(v, Q_CA) for v in c_a_raw[:2 * len(ALPHAS_OSC)]]
  i1 = 2 * len(ALPHAS_OSC)
  ca_real_A = [to_ba(v, Q_CA) for v in c_a_raw[i1:i1 + len(ALPHAS_REAL)]]
  i2 = i1 + len(ALPHAS_REAL)
  ca_cp_raw = c_a_raw[i2:i2 + P_C]
  i3 = i2 + P_C
  ca_tp_raw = c_a_raw[i3:i3 + P_T]
  ca_four_A = [0] + [to_ba(v, Q_CA) for v in c_a_raw[i3 + P_T:]]
  kca_four_A = [0] + [k * ca_four_A[k] for k in range(1, D_A + 1)]
  osc_a_A = [((n0 << BA) + n1 * MU1_A + n2 * MU2_A + n3 * MU3_A) for n0, n1, n2, n3 in ALPHAS_OSC]
  real_a_A = [((n0 << BA) + n1 * MU1_A + n2 * MU2_A + n3 * MU3_A) for n0, n1, n2, n3 in ALPHAS_REAL]
  adj_c0_H = (0, 0)
  for j in range(len(ALPHAS_OSC)): adj_c0_H = H.sub(adj_c0_H, c_a_H[2 * j])
  for j in range(len(ALPHAS_REAL)): adj_c0_H = H.sub(adj_c0_H, c_a_H[i1 + j])
  for j, (man, sh) in enumerate(cpoles):
    adj_c0_H = H.sub(adj_c0_H, H.div(c_a_H[i2 + j], H.add((ONE, ONE), H.from_dyadic(man, sh))))
  for j, (man, sh) in enumerate(tpoles):
    adj_c0_H = H.sub(adj_c0_H, H.div(c_a_H[i3 + j], H.add((ONE, ONE), H.from_dyadic(man, sh))))
  adj_c0_A = (adj_c0_H[0] + adj_c0_H[1]) >> (B - BA + 1)
  uP = 1 << (B - BP)
  uA = 1 << (B - BA)
  assert H.PI[1] - H.PI[0] < uP and H.LOG2[1] - H.LOG2[0] < uP and adj_c0_H[1] - adj_c0_H[0] < uA
  l1_cp = sum(abs(v) for v in c_p_raw) >> Q_CP
  l1_ca = sum(abs(v) for v in c_a_raw) >> Q_CA
  assert (24 ** L_DEG_P) > (1 << (BP - 20)) * (l1_cp + 16)
  assert (24 ** L_DEG_A) > (1 << (BA - 20)) * (l1_ca + 16)
  def _um(a, b): return -((-(a * b)) >> B)
  def _ud(a, b): assert b > 0; return ((a << B) + b - 1) // b
  def _emul(Mx, ex, My, ey, u): return _um(Mx + ex, ey) + _um(My, ex) + u
  def _ecmul(Mx, ex, My, ey, u): return _um(Mx + ex, ey) + _um(My, ex) + 2 * u
  def _ediv(Mx, ex, ym, ey, u):
    assert ym > ey
    yl = ym - ey
    return _ud(ex, yl) + _ud(_um(Mx, ey), (ym * yl) >> B) + u
  def _einv(ym, ey, u): assert ym > ey; return _ud(ey, (ym * (ym - ey)) >> B) + u
  def _epows(R, e1, km, u):
    o = [(ONE, 0)]; M = ONE; e = 0
    for _ in range(km): e = _ecmul(M, e, R, e1, u); M = _um(M, R); o.append((M, e))
    return o
  def _egoert(d, ks, ec, es, u):
    k1, k2, k3, _ = ks; assert d * d * ec <= (ONE >> 1)
    return (2 * d + 1) * u + 2 * _um(ec, k2), u + _um(ONE + es, d * (d + 1) * u + _um(ec, (4 * k3 + 2) // 3)) + _um(es, k1)
  def _ehorn(cf, ecl, Bb, R, ez, u):
    sr = B - Bb; Rh = R + ez; M = 0; E = 0; st = False
    for l in range(len(cf) - 1, -1, -1):
      ec = ecl[l]; ca = (abs(cf[l]) << sr) + ec
      if not st:
        if cf[l]: st = True
        E = _um(E, R) + ec; M = _um(M, R) + ca
      else: E = _um(Rh, E) + _um(M, ez) + ec + 2 * u; M = _um(M, R) + ca
    return E
  def _epb(band, Bb, Ld, Wm, WM, eW):
    u = 1 << (B - Bb); sr = B - Bb
    dr, pW, dpW, pWi, dpWi, (epW, edpW, epWi, edpWi, sfc, snc) = band
    def _gt(q, sc):
      assert q * 24 < ONE
      qp = ONE
      for _ in range(Ld + 1): qp = _um(qp, q)
      i1 = _ud(ONE, ONE - q)
      return _um(sc, _um(qp, i1)), _um(sc, _um((Ld + 1) * qp, _um(i1, i1)))
    tfh, tfd = _gt((WM + 63) >> 6, sfc); iW = _ud(ONE, Wm); tnh, tnd = _gt((iW + 63) >> 6, snc)
    eh = _ehorn(pW, epW, Bb, WM, eW, u) + tfh; ed = _ehorn(dpW, edpW, Bb, WM, eW, u) + tfd
    w2l = (Wm * Wm) >> B; ew2 = 2 * _um(WM, eW) + _um(eW, eW) + u
    eiW = _ecmul(WM, eW, _ud(ONE, w2l), _einv(w2l, ew2, u), u)
    eh += _ehorn(pWi, epWi, Bb, iW, eiW, u) + tnh; ed += _ehorn(dpWi, edpWi, Bb, iW, eiW, u) + tnd
    for pf, cf in dr:
      pl = pf << sr; ph = (pf + 1) << sr; ca = abs(cf) << sr
      dl = w2l + ((pl * pl) >> B); dh = WM + ph; edr = eW + u
      edj = (2 * _um(dh, edr) + _um(edr, edr) + u) + ew2
      eid = _einv(dl, edj, u); idh = _ud(ONE, dl)
      eq = _emul(ph, u, _um(dh, idh), _emul(dh, edr, idh, eid, u), u) + _emul(ph, u, _um(WM, idh), _emul(WM, eW, idh, eid, u), u)
      eh += _um(ca, eq) + 2 * u; ed += _um(ca, _ecmul(ONE, eq, ONE, eq, u)) + 2 * u
    return eh, ed
  def _gks(arr):
    return (sum(k * arr[k] for k in range(1, len(arr))), sum(k * k * arr[k] for k in range(1, len(arr))),
            sum(k * k * k * arr[k] for k in range(1, len(arr))), sum(arr))
  ks_sf = _gks([abs(v) << (B - BP) for v in S_suf_P])
  ks_kd = _gks([0] + [(k * abs(cp_four_raw[k - 1])) << (B - Q_CP) for k in range(1, D_P + 1)])
  caf_a = [0] + [abs(v) << (B - Q_CA) for v in c_a_raw[i3 + P_T:]]
  ks_af = _gks(caf_a); ks_ag = _gks([0] + [k * caf_a[k] for k in range(1, D_A + 1)])
  M_pp_l1 = sum(abs(v) for v in c_p_raw[len(EXPS_P):off_p_pol]) << (B - Q_CP)
  M_cp_l1 = sum(abs(v) for v in ca_cp_raw) << (B - Q_CA)
  M_tp_l1 = sum(abs(v) for v in ca_tp_raw) << (B - Q_CA)
  MU_H_v = [MU1_INT << (B - Q_EXP), MU2_INT << (B - Q_EXP), MU3_INT << (B - Q_EXP)]
  OMG_H_v = OMG_INT << (B - Q_EXP)
  ep_hi_H = H.exp(H.mul((OMG_H_v, OMG_H_v), H.HALF_PI))[1]
  eps_global = max(crest_res["eps_crest"], trough_res["eps_trough"])
  sh_hc = B - C.B
  global_reH_min = min(crest_res["reH_min"] >> sh_hc, trough_res["reH_min"] >> sh_hc)
  global_v_min = min(crest_res["v_min"] >> sh_hc, trough_res["v_min"] >> sh_hc)
  global_v_max = max(-((-crest_res["v_max"]) >> sh_hc), -((-trough_res["v_max"]) >> sh_hc))
  global_D_max = max(-((-crest_res["D_max"]) >> sh_hc), -((-trough_res["D_max"]) >> sh_hc))
  panel_D_list = [
    (0, -((-s0_H[1]) >> sh_hc), -((-crest_res["D_max"]) >> sh_hc)),
    (C.sub(C.PI, (-((-sig0_H[1]) >> sh_hc), -((-sig0_H[1]) >> sh_hc)))[0], C.PI[1], -((-trough_res["D_max"]) >> sh_hc)),
  ]
  global_p_max = max(-((-crest_res["p_max"]) >> sh_hc), -((-trough_res["p_max"]) >> sh_hc))
  crest_S_lo = C.ONE; crest_S_hi = -C.ONE; crest_C_lo = C.ONE; crest_C_hi = -C.ONE
  s_cr_c, c_cr_c = C.sincos((crest_res["th_lo"] >> sh_hc, -((-crest_res["th_hi"]) >> sh_hc)))
  crest_S_lo = min(crest_S_lo, s_cr_c[0]); crest_S_hi = max(crest_S_hi, s_cr_c[1])
  crest_C_lo = min(crest_C_lo, c_cr_c[0]); crest_C_hi = max(crest_C_hi, c_cr_c[1])
  adj_int_total = crest_res["adj_int_crest"] + trough_res["adj_int_trough"]
  signed_int_total = H.add(crest_res["signed_int_crest"], trough_res["signed_int_trough"])
  # --- Loop over all panels ---
  for p_idx, (nL, nR, sh_p, N_ord) in enumerate(panels):
    m_H = H.shift(H.mul_int(H.PI, nL + nR), -(sh_p + 1))
    b_H = H.shift(H.mul_int(H.PI, nR - nL), -(sh_p + 1))
    sL_H = H.shift(H.mul_int(H.PI, nL), -sh_p)
    sR_H = H.shift(H.mul_int(H.PI, nR), -sh_p)
    m_C = C.shift(C.mul_int(C.PI, nL + nR), -(sh_p + 1))
    b_C = C.shift(C.mul_int(C.PI, nR - nL), -(sh_p + 1))
    # 1. Bernstein ellipse E_4 certification
    eb = certify_panel_ellipse(m_C, b_C)
    if eb["reH_min"] < global_reH_min: global_reH_min = eb["reH_min"]
    if eb["v_min"] < global_v_min: global_v_min = eb["v_min"]
    if eb["v_max"] > global_v_max: global_v_max = eb["v_max"]
    m_mid_C = (m_C[0] + m_C[1]) >> 1
    A_c = m_mid_C.bit_length() - C.B - 1
    sig_mid_C = C.PI[1] - m_mid_C
    A_t = sig_mid_C.bit_length() - C.B - 1
    band_pp = make_pole_band(poles_p, c_p_raw[len(EXPS_P):off_p_pol], Q_CP, A_c, BP, L_DEG_P, B)
    band_cp = make_pole_band(cpoles, ca_cp_raw, Q_CA, A_c, BA, L_DEG_A, B)
    band_tp = make_pole_band(tpoles, ca_tp_raw, Q_CA, A_t, BA, L_DEG_A, B)
    # 3. Evaluate all N_ord Chebyshev-Gauss nodes s_j = m + b * cos(u_j)
    cos_u, C_rows, fejer_w = cheb_cache[N_ord]
    assert m_H[1] - m_H[0] < uP and b_H[1] - b_H[0] < uP
    m_fix_P = (m_H[0] + m_H[1]) >> (B - BP + 1)
    b_fix_P = (b_H[0] + b_H[1]) >> (B - BP + 1)
    Y_R = [0] * N_ord
    Y_adj = [0] * N_ord
    Y_p = [0] * N_ord
    Y_Dr = [0] * N_ord
    Y_Di = [0] * N_ord
    Y_pJp = [0] * N_ord
    sh_BP_BA = BP - BA
    sh_hbp = B - BP
    for j in range(N_ord):
      assert cos_u[j][1] - cos_u[j][0] < uP
      cu_P = (cos_u[j][0] + cos_u[j][1]) >> (B - BP + 1)
      s_P = m_fix_P + ((b_fix_P * cu_P) >> BP)
      assert sL_H[1] <= (s_P << sh_hbp) <= sR_H[0], "Perturbed node left panel!"
      sig_P = PI_P - s_P
      sh_P, ch_P = sincos_fix(s_P >> 1, BP, HPI_P)
      rho_P = sh_P << 1
      cz_P = ((ch_P * ch_P) >> (BP - 1)) - ONE_P
      sz_P = (sh_P * ch_P) >> (BP - 1)
      wr_P = (sh_P * sh_P) >> (BP - 1)
      wi_P = -sz_P
      if A_c >= 0:
        Wcr_P = wr_P >> A_c; Wci_P = wi_P >> A_c
      else:
        Wcr_P = wr_P << (-A_c); Wci_P = wi_P << (-A_c)
      lrho_P = log_fix(rho_P, BP, LOG2_P)
      argw_P = -(sig_P >> 1)
      def cpow_w_P(mu_p):
        mag = exp_fix((mu_p * lrho_P) >> BP, BP, LOG2_P)
        sn, cs = sincos_fix((mu_p * argw_P) >> BP, BP, HPI_P)
        return (mag * cs) >> BP, (mag * sn) >> BP
      m1r, m1i = cpow_w_P(MU1_P)
      m2r, m2i = cpow_w_P(MU2_P)
      m3r, m3i = cpow_w_P(MU3_P)
      def _pows(xr, xi, kmax):
        out = [(ONE_P, 0)]
        cr, ci = ONE_P, 0
        for _ in range(kmax):
          cr, ci = (cr * xr - ci * xi) >> BP, (cr * xi + ci * xr) >> BP
          out.append((cr, ci))
        return out
      wp_P = _pows(wr_P, wi_P, 8)
      m1p_P = _pows(m1r, m1i, 10)
      m2p_P = _pows(m2r, m2i, 3)
      m3p_P = _pows(m3r, m3i, 2)
      # --- Primal H and D at BP bits ---
      Hr = ONE_P; Hi = 0; Dr = 0; Di = 0
      for idx, (n0, n1, n2, n3) in enumerate(EXPS_P):
        ar, ai = wp_P[n0]
        if n1:
          br, bi = m1p_P[n1]
          ar, ai = (ar * br - ai * bi) >> BP, (ar * bi + ai * br) >> BP
        if n2:
          br, bi = m2p_P[n2]
          ar, ai = (ar * br - ai * bi) >> BP, (ar * bi + ai * br) >> BP
        if n3:
          br, bi = m3p_P[n3]
          ar, ai = (ar * br - ai * bi) >> BP, (ar * bi + ai * br) >> BP
        cj = cp_pow_P[idx]
        Hr += (cj * ar) >> BP; Hi += (cj * ai) >> BP
        cja = (cj * cp_exp_a_P[idx]) >> BP
        er = (ch_P * ar - sh_P * ai) >> BP
        ei = (ch_P * ai + sh_P * ar) >> BP
        Dr += (cja * er) >> BP; Di += (cja * ei) >> BP
      phr, phi_, pdr, pdi = eval_pole_band_fix(band_pp, Wcr_P, Wci_P, BP)
      Hr += phr; Hi += phi_
      Dr += (ch_P * pdr - sh_P * pdi) >> BP
      Di += (ch_P * pdi + sh_P * pdr) >> BP
      sfr, sfi = goertzel_fix(S_suf_P, cz_P, sz_P, BP)
      Hr += (wr_P * sfr - wi_P * sfi) >> BP
      Hi += (wr_P * sfi + wi_P * sfr) >> BP
      dfr, dfi = goertzel_fix(kd_P, cz_P, sz_P, BP)
      Dr += (rho_P * dfi) >> BP
      Di -= (rho_P * dfr) >> BP
      V2_P = (Hr * Hr + Hi * Hi) >> BP
      V4_P = (V2_P * V2_P) >> BP
      reDH_P = (Dr * Hr + Di * Hi) >> BP
      st0_P, ct0_P = sincos_fix(sig_P // 6, BP, HPI_P)
      im_t3_P = (st0_P * Hr - ct0_P * Hi) >> BP
      R_P = ((ch_P * V4_P) >> BP) + 3 * ((V2_P * reDH_P) >> BP) - (im_t3_P << 1)
      Y_R[j] = R_P
      V_P = isqrt(V2_P << BP)
      Jp_P = (R_P << BP) // V_P
      # --- Adjoint F_H, R_adj, and p*J' at BA bits ---
      sh_A = sh_P >> sh_BP_BA; ch_A = ch_P >> sh_BP_BA
      cz_A = cz_P >> sh_BP_BA; sz_A = sz_P >> sh_BP_BA
      wr_A = wr_P >> sh_BP_BA; wi_A = wi_P >> sh_BP_BA
      Wcr_A = Wcr_P >> sh_BP_BA; Wci_A = Wci_P >> sh_BP_BA
      # 1 + z = 2*ch^2 + i*2*sh*ch
      z1r_A = (ch_A * ch_A) >> (BA - 1)
      z1i_A = sz_A
      if A_t >= 0:
        Wtr_A = z1r_A >> A_t; Wti_A = z1i_A >> A_t
      else:
        Wtr_A = z1r_A << (-A_t); Wti_A = z1i_A << (-A_t)
      lrho_A = lrho_P >> sh_BP_BA; argw_A = argw_P >> sh_BP_BA
      olr_A = (OMG_A * lrho_A) >> BA
      oaw_A = (OMG_A * argw_A) >> BA
      sn_ol, cs_ol = sincos_fix(olr_A, BA, HPI_A)
      ep_o = exp_fix(-oaw_A, BA, LOG2_A)
      em_o = exp_fix(oaw_A, BA, LOG2_A)
      wiw_r = (ep_o * cs_ol) >> BA; wiw_i = (ep_o * sn_ol) >> BA
      wmiw_r = (em_o * cs_ol) >> BA; wmiw_i = -((em_o * sn_ol) >> BA)
      wp_A = [(x >> sh_BP_BA, y >> sh_BP_BA) for x, y in wp_P]
      m1p_A = [(x >> sh_BP_BA, y >> sh_BP_BA) for x, y in m1p_P]
      m2p_A = [(x >> sh_BP_BA, y >> sh_BP_BA) for x, y in m2p_P]
      m3p_A = [(x >> sh_BP_BA, y >> sh_BP_BA) for x, y in m3p_P]
      Fr = adj_c0_A; Fi = 0; sGr = 0; sGi = 0
      nhr = sh_A >> 1; nhi = -(ch_A >> 1)
      # 1. Fixed G_{m0}(z)*log(1+z):
      lz1r_A = log_fix(ch_A << 1, BA, LOG2_A)
      lz1i_A = (s_P >> 1) >> sh_BP_BA
      Gmr = ta_A[M0]; Gmi = 0; dGmr = 0; dGmi = 0
      for m in range(M0 - 1, -1, -1):
        dGmr, dGmi = ((dGmr * z1r_A - dGmi * z1i_A) >> BA) + Gmr, ((dGmr * z1i_A + dGmi * z1r_A) >> BA) + Gmi
        Gmr, Gmi = ((Gmr * z1r_A - Gmi * z1i_A) >> BA) + ta_A[m], ((Gmr * z1i_A + Gmi * z1r_A) >> BA)
      zGmr = (cz_A * dGmr - sz_A * dGmi) >> BA
      zGmi = (cz_A * dGmi + sz_A * dGmr) >> BA
      Fr += (Gmr * lz1r_A - Gmi * lz1i_A) >> BA
      Fi += (Gmr * lz1i_A + Gmi * lz1r_A) >> BA
      t_sh = (sh_A * sh_A) // (ch_A << 1)
      sz1r = sh_A >> 1; sz1i = t_sh
      sGr += ((sh_A * ((zGmr * lz1r_A - zGmi * lz1i_A) >> BA)) >> BA) + ((Gmr * sz1r - Gmi * sz1i) >> BA)
      sGi += ((sh_A * ((zGmr * lz1i_A + zGmi * lz1r_A) >> BA)) >> BA) + ((Gmr * sz1i + Gmi * sz1r) >> BA)
      # 2. Oscillatory crest powers (shift -1 already in adj_c0_A!)
      for idx, (n0, n1, n2, n3) in enumerate(ALPHAS_OSC):
        ar, ai = wp_A[n0]
        if n1:
          br, bi = m1p_A[n1]
          ar, ai = (ar * br - ai * bi) >> BA, (ar * bi + ai * br) >> BA
        if n2:
          br, bi = m2p_A[n2]
          ar, ai = (ar * br - ai * bi) >> BA, (ar * bi + ai * br) >> BA
        if n3:
          br, bi = m3p_A[n3]
          ar, ai = (ar * br - ai * bi) >> BA, (ar * bi + ai * br) >> BA
        pr = (ar * wiw_r - ai * wiw_i) >> BA; pi_ = (ar * wiw_i + ai * wiw_r) >> BA
        mr = (ar * wmiw_r - ai * wmiw_i) >> BA; mi = (ar * wmiw_i + ai * wmiw_r) >> BA
        bcr = (pr + mr) >> 1; bci = (pi_ + mi) >> 1
        bsr = (pi_ - mi) >> 1; bsi = (mr - pr) >> 1
        cc = ca_osc_A[2 * idx]; cs = ca_osc_A[2 * idx + 1]
        Fr += ((cc * bcr + cs * bsr) >> BA)
        Fi += ((cc * bci + cs * bsi) >> BA)
        aA = osc_a_A[idx]
        npr = (aA * pr - OMG_A * pi_) >> BA; npi = (aA * pi_ + OMG_A * pr) >> BA
        nmr = (aA * mr + OMG_A * mi) >> BA; nmi = (aA * mi - OMG_A * mr) >> BA
        d1r = (nhr * npr - nhi * npi) >> BA; d1i = (nhr * npi + nhi * npr) >> BA
        d2r = (nhr * nmr - nhi * nmi) >> BA; d2i = (nhr * nmi + nhi * nmr) >> BA
        dbcr = (d1r + d2r) >> 1; dbci = (d1i + d2i) >> 1
        dbsr = (d1i - d2i) >> 1; dbsi = (d2r - d1r) >> 1
        sGr += ((cc * dbcr + cs * dbsr) >> BA)
        sGi += ((cc * dbci + cs * dbsi) >> BA)
      # 3. Real crest powers
      for idx, (n0, n1, n2, n3) in enumerate(ALPHAS_REAL):
        ar, ai = wp_A[n0]
        if n1:
          br, bi = m1p_A[n1]
          ar, ai = (ar * br - ai * bi) >> BA, (ar * bi + ai * br) >> BA
        if n2:
          br, bi = m2p_A[n2]
          ar, ai = (ar * br - ai * bi) >> BA, (ar * bi + ai * br) >> BA
        if n3:
          br, bi = m3p_A[n3]
          ar, ai = (ar * br - ai * bi) >> BA, (ar * bi + ai * br) >> BA
        cj = ca_real_A[idx]
        Fr += (cj * ar) >> BA; Fi += (cj * ai) >> BA
        cja = (cj * real_a_A[idx]) >> BA
        dr = (nhr * ar - nhi * ai) >> BA; di = (nhr * ai + nhi * ar) >> BA
        sGr += (cja * dr) >> BA; sGi += (cja * di) >> BA
      # 4. Crest poles (banded)
      cpr, cpi, cpdr, cpdi = eval_pole_band_fix(band_cp, Wcr_A, Wci_A, BA)
      Fr += cpr; Fi += cpi
      sGr += (nhr * cpdr - nhi * cpdi) >> BA
      sGi += (nhr * cpdi + nhi * cpdr) >> BA
      tpr, tpi, tpdr, tpdi = eval_pole_band_fix(band_tp, Wtr_A, Wti_A, BA)
      Fr += tpr; Fi += tpi
      sGr += (sz1r * tpdr - sz1i * tpdi) >> BA
      sGi += (sz1r * tpdi + sz1i * tpdr) >> BA
      # 6. Adjoint Fourier via Goertzel
      afr, afi = goertzel_fix(ca_four_A, cz_A, sz_A, BA)
      Fr += afr; Fi += afi
      ag_r, ag_i = goertzel_fix(kca_four_A, cz_A, sz_A, BA)
      sGr += (sh_A * ag_r) >> BA; sGi += (sh_A * ag_i) >> BA
      # --- Compute p, R_adj (at BA bits), and p*J' (at BP bits!) ---
      Hr_A = Hr >> sh_BP_BA; Hi_A = Hi >> sh_BP_BA
      Dr_A = Dr >> sh_BP_BA; Di_A = Di >> sh_BP_BA
      V_A = V_P >> sh_BP_BA; V2_A = V2_P >> sh_BP_BA
      V3_A = (V2_A * V_A) >> BA
      st0_A = st0_P >> sh_BP_BA; ct0_A = ct0_P >> sh_BP_BA
      C_A = (((ct0_A * Hr_A + st0_A * Hi_A) >> BA) << BA) // V_A
      S_A = (((st0_A * Hr_A - ct0_A * Hi_A) >> BA) << BA) // V_A
      p_A = ((-Fi) << BA) // C_A
      I0_qp_A = -((V3_A * sGr) >> BA)
      I0_A = (sh_A * V3_A) >> BA
      imDH_A = (Di_A * Hr_A - Dr_A * Hi_A) >> BA
      imDoH_A = (imDH_A << BA) // V2_A
      I0_Cp_A = (((I0_A * S_A) >> BA) // 6) + (((((V3_A * S_A) >> BA) * imDoH_A) >> BA) >> 1)
      I0_pp_A = ((I0_qp_A - ((p_A * I0_Cp_A) >> BA)) << BA) // C_A
      R_adj_A = I0_pp_A + ((Fr * INV3_A) >> BA) + B_PI_A
      Y_adj[j] = R_adj_A
      Y_p[j] = p_A
      Y_Dr[j] = Dr_A
      Y_Di[j] = Di_A
      Y_pJp[j] = (p_A * Jp_P) >> BA
    L_cs = isqrt(2 * N_ord - 1) + 1
    sh_4N = 2 * N_ord
    def _bern_tail_H(M_C_val):
      num = 8 * M_C_val
      sh_tot = C.B + sh_4N - B
      if sh_tot >= 0:
        return (num + (3 << sh_tot) - 1) // (3 << sh_tot)
      return ((num << (-sh_tot)) + 2) // 3
    T_R = _bern_tail_H(eb["M_R"])
    T_adj = _bern_tail_H(eb["M_adj"])
    T_pJp = _bern_tail_H(eb["M_pJp"])
    T_p = _bern_tail_H(eb["M_p"])
    T_D = _bern_tail_H(eb["BD_E"])
    # --- Exact uniform per-panel fixed-point node error derivation (zero heuristic shifts) ---
    sh_Lp, ch_Lp = H.sincos(H.shift(sL_H, -1))
    sh_Rp, ch_Rp = H.sincos(H.shift(sR_H, -1))
    rho_min = sh_Lp[0] << 1; rho_max = sh_Rp[1] << 1
    ch_min = ch_Rp[0]; ch_max = ch_Lp[1]
    Wc_min = (rho_min >> A_c) if A_c >= 0 else (rho_min << (-A_c))
    Wc_max = (-((-rho_max) >> A_c)) if A_c >= 0 else (rho_max << (-A_c))
    Wt_min = ((ch_min << 1) >> A_t) if A_t >= 0 else ((ch_min << 1) << (-A_t))
    Wt_max = (-((-(ch_max << 1)) >> A_t)) if A_t >= 0 else ((ch_max << 1) << (-A_t))
    e_sP = 8 * uP
    e_scP = ((1 << 22) + 2) * uP
    e_rhoP = 2 * e_scP
    e_czP = 2 * _emul(ONE, e_scP, ONE, e_scP, uP)
    e_szP = e_czP; e_wP = e_czP + e_szP
    e_WcP = -((-e_wP) >> A_c) + 2 * uP if A_c >= 0 else (e_wP << (-A_c))
    e_lrhoP = (1 << 15) * uP + _ud(e_rhoP, rho_min - e_rhoP)
    lrho_max = max(H.max_abs(H.log((rho_min, rho_min))), H.max_abs(H.log((rho_max, rho_max))))
    e_argwP = 2 * uP
    def _ecpow_P(mv):
      ex = _um(mv, e_lrhoP) + uP; assert ex <= (ONE >> 2)
      mhi = H.exp(H.mul((mv, mv), H.log((rho_max, rho_max))))[1]
      emag = _um(mhi, (1 << 19) * uP + 2 * ex) + uP
      esc = (1 << 22) * uP + _um(mv, e_argwP) + uP
      return mhi, 2 * _emul(mhi, emag, ONE, esc, uP)
    def _eprod(t, wp_, m1_, m2_, m3_, u):
      n0, n1, n2, n3 = t; Ma, ea = wp_[n0]
      if n1: Mb, eb_ = m1_[n1]; ea = _ecmul(Ma, ea, Mb, eb_, u); Ma = _um(Ma, Mb)
      if n2: Mb, eb_ = m2_[n2]; ea = _ecmul(Ma, ea, Mb, eb_, u); Ma = _um(Ma, Mb)
      if n3: Mb, eb_ = m3_[n3]; ea = _ecmul(Ma, ea, Mb, eb_, u); Ma = _um(Ma, Mb)
      return Ma, ea
    m1_hi, e_m1 = _ecpow_P(MU_H_v[0]); m2_hi, e_m2 = _ecpow_P(MU_H_v[1]); m3_hi, e_m3 = _ecpow_P(MU_H_v[2])
    wpe = _epows(rho_max, e_wP, 8, uP); m1pe = _epows(m1_hi, e_m1, 10, uP)
    m2pe = _epows(m2_hi, e_m2, 3, uP); m3pe = _epows(m3_hi, e_m3, 2, uP)
    e_H = 0; e_D = 0
    for idx, t in enumerate(EXPS_P):
      Ma, ea = _eprod(t, wpe, m1pe, m2pe, m3pe, uP)
      cj_abs = abs(c_p_raw[idx]) << (B - Q_CP)
      e_H += _um(cj_abs, ea) + 2 * uP
      av = (t[0] << B) + t[1] * MU_H_v[0] + t[2] * MU_H_v[1] + t[3] * MU_H_v[2]
      e_D += 2 * _emul(_um(cj_abs, av), uP, Ma, _ecmul(ONE, 2 * e_scP, Ma, ea, uP), uP)
    eh_pp, ed_pp = _epb(band_pp, BP, L_DEG_P, Wc_min, Wc_max, e_WcP)
    e_H += eh_pp; e_D += _ecmul(ONE, 2 * e_scP, M_pp_l1, ed_pp, uP)
    esfr, esfi = _egoert(D_P - 1, ks_sf, e_czP, e_szP, uP)
    e_H += _ecmul(rho_max, e_wP, ks_sf[3], esfr + esfi, uP)
    edfr, edfi = _egoert(D_P, ks_kd, e_czP, e_szP, uP)
    e_D += _emul(rho_max, e_rhoP, ks_kd[3], edfr, uP) + _emul(rho_max, e_rhoP, ks_kd[3], edfi, uP)
    V_max = eb["v_max"] << sh_hc; V_min = eb["v_min"] << sh_hc; D_max_E = eb["BD_E"] << sh_hc
    V2_max = _um(V_max, V_max); V2_min = (V_min * V_min) >> B
    e_V2 = 2 * _um(V_max, e_H) + _um(e_H, e_H) + 2 * uP
    e_V4 = 2 * _um(V2_max, e_V2) + _um(e_V2, e_V2) + uP
    e_reDH = _ecmul(D_max_E, e_D, V_max, e_H, uP)
    e_st0 = ((1 << 22) + 2) * uP
    e_imt3 = _ecmul(ONE, 2 * e_st0, V_max, e_H, uP)
    e_R_op = _emul(ONE, e_scP, _um(V2_max, V2_max), e_V4, uP) + 3 * _emul(V2_max, e_V2, _um(D_max_E, V_max), e_reDH, uP) + 2 * e_imt3
    M_R_H = eb["M_R"] << sh_hc; M_p_H = eb["M_p"] << sh_hc
    M_adj_H = eb["M_adj"] << sh_hc; BF_H = eb["BF_E"] << sh_hc; BG_H = eb["BG_E"] << sh_hc
    C_min = eb["delta_C"] << sh_hc
    e_R_arg = _um(_ud(8 * M_R_H, 9 * b_H[0]), e_sP)
    e_D_arg = _um(_ud(8 * D_max_E, 9 * b_H[0]), e_sP)
    eta_R_H = e_R_op + e_R_arg
    eta_D_H = e_D + e_D_arg + uA
    assert V2_min > e_V2
    e_V = _ud(e_V2, 2 * H.sqrt((V2_min - e_V2, V2_min - e_V2))[0]) + uP
    e_scA = e_scP + uA; e_czA = e_czP + uA; e_szA = e_szP + uA; e_WcA = e_WcP + 2 * uA
    e_z1A = 2 * _emul(ONE, e_scA, ONE, e_scA, uA) + e_szA
    e_WtA = -((-e_z1A) >> A_t) + 2 * uA if A_t >= 0 else (e_z1A << (-A_t))
    e_olr = _emul(OMG_H_v, uA, lrho_max, e_lrhoP + uA, uA)
    e_oaw = _emul(OMG_H_v, uA, H.HALF_PI[1], e_argwP + uA, uA); assert e_oaw <= (ONE >> 2)
    e_scol = (1 << 22) * uA + e_olr
    e_epo = _um(ep_hi_H, (1 << 19) * uA + 2 * e_oaw) + uA
    e_wiw = 2 * _emul(ep_hi_H, e_epo, ONE, e_scol, uA)
    wpAe = [(M, e + 2 * uA) for M, e in wpe]; m1pAe = [(M, e + 2 * uA) for M, e in m1pe]
    m2pAe = [(M, e + 2 * uA) for M, e in m2pe]; m3pAe = [(M, e + 2 * uA) for M, e in m3pe]
    e_F = 2 * uA; e_sG = 0
    z1_min = ch_min << 1; z1_max = ch_max << 1
    e_lz1 = (1 << 15) * uA + _ud(2 * e_scA, z1_min - 2 * e_scA) + uA
    lz1_max = max(H.max_abs(H.log((z1_min, z1_min))), H.max_abs(H.log((z1_max, z1_max)))) + H.HALF_PI[1]
    M_Gm = abs(ta_raw[M0]) << (B - Q_TA); e_Gm = uA; M_dGm = 0; e_dGm = 0
    for m in range(M0 - 1, -1, -1):
      e_dGm = _ecmul(M_dGm, e_dGm, z1_max, e_z1A, uA) + e_Gm
      M_dGm = _um(M_dGm, z1_max) + M_Gm
      e_Gm = _ecmul(M_Gm, e_Gm, z1_max, e_z1A, uA) + uA
      M_Gm = _um(M_Gm, z1_max) + (abs(ta_raw[m]) << (B - Q_TA))
    e_zGm = _ecmul(ONE, e_czA + e_szA, M_dGm, e_dGm, uA)
    e_F += _ecmul(M_Gm, e_Gm, lz1_max, e_lz1, uA)
    e_tsh = _ediv(ONE, 2 * _um(ONE, e_scA) + _um(e_scA, e_scA) + uA, z1_min, 2 * e_scA, uA)
    e_sz1 = e_scA + e_tsh + uA; sz1_hi = ONE + _ud(ONE, z1_min)
    e_sG += 2 * _emul(ONE, e_scA, _um(M_dGm, lz1_max), _ecmul(M_dGm, e_zGm, lz1_max, e_lz1, uA), uA)
    e_sG += _ecmul(M_Gm, e_Gm, sz1_hi, e_sz1, uA)
    e_nh = e_scA + 2 * uA
    for idx, t in enumerate(ALPHAS_OSC):
      Ma, ea = _eprod(t, wpAe, m1pAe, m2pAe, m3pAe, uA)
      e_pm = _ecmul(Ma, ea, ep_hi_H, e_wiw, uA); M_pm = _um(Ma, ep_hi_H)
      csum = (abs(c_a_raw[2 * idx]) + abs(c_a_raw[2 * idx + 1])) << (B - Q_CA)
      e_F += _um(csum, e_pm + 2 * uA) + 4 * uA
      nu_hi = (t[0] << B) + t[1] * MU_H_v[0] + t[2] * MU_H_v[1] + t[3] * MU_H_v[2] + OMG_H_v
      e_np = _ecmul(nu_hi, (t[1] + t[2] + t[3] + 1) * uA, M_pm, e_pm, uA)
      e_sG += _um(csum, _ecmul(ONE, e_nh, _um(nu_hi, M_pm), e_np, uA) + 2 * uA) + 4 * uA
    for idx, t in enumerate(ALPHAS_REAL):
      Ma, ea = _eprod(t, wpAe, m1pAe, m2pAe, m3pAe, uA)
      cj_abs = abs(c_a_raw[i1 + idx]) << (B - Q_CA)
      e_F += _um(cj_abs, ea) + 2 * uA
      av = (t[0] << B) + t[1] * MU_H_v[0] + t[2] * MU_H_v[1] + t[3] * MU_H_v[2]
      e_sG += 2 * _emul(_um(cj_abs, av), _um(cj_abs, (t[1] + t[2] + t[3]) * uA) + uA, Ma, _ecmul(ONE, e_nh, Ma, ea, uA), uA)
    eh_cp, ed_cp = _epb(band_cp, BA, L_DEG_A, Wc_min, Wc_max, e_WcA)
    e_F += eh_cp; e_sG += _ecmul(ONE, e_nh, M_cp_l1, ed_cp, uA)
    eh_tp, ed_tp = _epb(band_tp, BA, L_DEG_A, Wt_min, Wt_max, e_WtA)
    e_F += eh_tp; e_sG += _ecmul(sz1_hi, e_sz1, M_tp_l1, ed_tp, uA)
    eafr, eafi = _egoert(D_A, ks_af, e_czA, e_szA, uA)
    e_F += eafr + eafi
    eagr, eagi = _egoert(D_A, ks_ag, e_czA, e_szA, uA)
    e_sG += _emul(ONE, e_scA, ks_ag[3], eagr, uA) + _emul(ONE, e_scA, ks_ag[3], eagi, uA)
    e_HA = e_H + 2 * uA; e_DA = e_D + 2 * uA; e_VA = e_V + uA; e_V2A = e_V2 + uA
    V3_max = _um(V2_max, V_max); e_V3A = _emul(V2_max, e_V2A, V_max, e_VA, uA)
    e_CA = _ediv(V_max, _ecmul(ONE, 2 * (e_st0 + uA), V_max, e_HA, uA), V_min, e_VA, uA)
    e_p_op = _ediv(BF_H, e_F, C_min, e_CA, uA)
    e_p_arg = _um(_ud(8 * M_p_H, 9 * b_H[0]), e_sP)
    eta_p_H = e_p_op + e_p_arg
    e_I0qp = _emul(V3_max, e_V3A, BG_H, e_sG, uA)
    e_I0A = _emul(ONE, e_scA, V3_max, e_V3A, uA)
    e_imDoH = _ediv(_um(D_max_E, V_max), _ecmul(D_max_E, e_DA, V_max, e_HA, uA), V2_min, e_V2A, uA)
    imDoH_max = _ud(_um(D_max_E, V_max), V2_min)
    e_V3S = _emul(V3_max, e_V3A, ONE, e_CA, uA)
    e_I0Cp = ((_emul(V3_max, e_I0A, ONE, e_CA, uA) + 5) // 6 + uA) + (((_emul(V3_max, e_V3S, imDoH_max, e_imDoH, uA) + 1) >> 1) + uA)
    M_I0Cp = _um(V3_max, ONE) + _um(V3_max, imDoH_max)
    e_I0pp = _ediv(_um(V3_max, BG_H) + _um(M_p_H, M_I0Cp), e_I0qp + _emul(M_p_H, e_p_op, M_I0Cp, e_I0Cp, uA), C_min, e_CA, uA)
    e_Radj_op = e_I0pp + _emul(BF_H, e_F, (ONE + 2) // 3, uA, uA) + 2 * uA
    e_Radj_arg = _um(_ud(8 * M_adj_H, 9 * b_H[0]), e_sP)
    eta_adj_H = e_Radj_op + e_Radj_arg
    peak_p_H = cheb_peak_upper(Y_p, C_rows, BA, H)
    sup_p_H = peak_p_H + (1 + L_cs) * T_p + L_cs * eta_p_H
    sup_p_C = -((-sup_p_H) >> sh_hc)
    if sup_p_C > global_p_max:
      global_p_max = sup_p_C
    sup_Dr_H = cheb_peak_upper(Y_Dr, C_rows, BA, H) + (1 + L_cs) * T_D + L_cs * eta_D_H
    sup_Di_H = cheb_peak_upper(Y_Di, C_rows, BA, H) + (1 + L_cs) * T_D + L_cs * eta_D_H
    sup_D_H = H.sqrt(H.add(H.sqr((0, sup_Dr_H)), H.sqr((0, sup_Di_H))))[1]
    sup_D_C = -((-sup_D_H) >> sh_hc)
    if sup_D_C > global_D_max:
      global_D_max = sup_D_C
    panel_D_list.append((C.sub(m_C, b_C)[0], C.add(m_C, b_C)[1], sup_D_C))
    _, _, S_iv_p, C_iv_p = certify_panel_theta(C.sub(m_C, b_C)[0], C.add(m_C, b_C)[1], eb["v_min"], sup_D_C, eb["BHm1_E"])
    if (nL << 10) < (1 << sh_p):
      if S_iv_p[0] < crest_S_lo: crest_S_lo = S_iv_p[0]
      if S_iv_p[1] > crest_S_hi: crest_S_hi = S_iv_p[1]
      if C_iv_p[0] < crest_C_lo: crest_C_lo = C_iv_p[0]
      if C_iv_p[1] > crest_C_hi: crest_C_hi = C_iv_p[1]
    peak_R_H = cheb_peak_upper(Y_R, C_rows, BP, H)
    sup_R_H = peak_R_H + (1 + L_cs) * T_R + L_cs * eta_R_H
    sL_18 = H.exp(H.mul(H.from_rat(1, 8), H.log(sL_H)))
    eps_panel = H.div((0, sup_R_H), sL_18)[1]
    if eps_panel > eps_global:
      eps_global = eps_panel
    peak_adj_H = cheb_peak_upper(Y_adj, C_rows, BA, H)
    sup_adj_H = peak_adj_H + (1 + L_cs) * T_adj + L_cs * eta_adj_H
    sR_98 = H.exp(H.mul(H.from_rat(9, 8), H.log(sR_H)))
    sL_98 = H.exp(H.mul(H.from_rat(9, 8), H.log(sL_H)))
    adj_panel = H.mul(H.from_rat(64, 9), H.mul((0, sup_adj_H), H.sub(sR_98, sL_98)))[1]
    adj_int_total += adj_panel
    dot_pJp = (0, 0)
    for j in range(N_ord):
      yj = Y_pJp[j] << sh_hbp
      dot_pJp = H.add(dot_pJp, H.mul(fejer_w[j], (yj, yj)))
    v_lo_H = (V_min, V_min)
    Jp_abs_H = H.div((0, sup_R_H), v_lo_H)[1]
    e_Jp_op = _ediv(sup_R_H, e_R_op, V_min, e_V, uP)
    e_pJp_op = _emul(sup_p_H, e_p_op, Jp_abs_H, e_Jp_op, uP)
    M_Jp_H = _ud(M_R_H, V_min)
    e_pJp_arg = _um(_um(_ud(8 * M_p_H, 9 * b_H[0]), Jp_abs_H) + _um(sup_p_H, _ud(8 * M_Jp_H, 9 * b_H[0])), e_sP)
    eta_pJp_H = e_pJp_op + e_pJp_arg
    quad_err = H.mul(b_H, (0, 2 * T_pJp + eta_pJp_H))[1]
    panel_signed = H.shift(H.neg(H.mul(b_H, dot_pJp)), -1)
    panel_signed = (panel_signed[0] - quad_err, panel_signed[1] + quad_err)
    signed_int_total = H.add(signed_int_total, panel_signed)
  # 6. Certify global Harmonic Minimum Principle & bounds
  assert global_reH_min > (C.ONE * 7) // 10, f"Harmonic Min Principle failed: Re(H)={global_reH_min / C.ONE}"
  assert global_v_min > (C.ONE * 7) // 10
  r_hi, max_row_contr, crest_row_contr = verify_contraction(
    H, C, eval_point_real, eps_global,
    (crest_S_lo, crest_S_hi), (crest_C_lo, crest_C_hi),
    panel_D_list, global_v_min
  )
  pi_18_H = H.exp(H.mul(H.from_rat(1, 8), H.log(H.PI)))
  E_bc = H.mul(H.shift(pi_18_H, 3), (0, Delta_bc))[1]
  E_lin = H.mul((0, r_hi), (0, E_bc + adj_int_total))[1]
  u_max = H.mul(H.shift(pi_18_H, 3), (0, r_hi))[1]
  assert u_max < (ONE >> 20)
  v_max_H = (global_v_max << sh_hc, global_v_max << sh_hc)
  C_I0 = H.shift(H.mul(H.sqr(v_max_H), v_max_H), -1)[1]
  C_nu_iv = H.add(H.add(H.from_rat(15, 100), H.from_rat(325, 10)), H.mul(H.from_rat(81, 10), (0, C_I0)))
  pi_54_H = H.exp(H.mul(H.from_rat(5, 4), H.log(H.PI)))
  p_max_H = (global_p_max << sh_hc, global_p_max << sh_hc)
  E_nl = H.mul(H.mul(p_max_H, C_nu_iv), H.mul(H.mul(H.from_rat(4, 5), pi_54_H), H.sqr((0, r_hi))))[1]
  tot_err = E_lin + E_nl
  F_iv = (signed_int_total[0] - tot_err, signed_int_total[1] + tot_err)
  S_iv = H.mul(S_nom, H.exp(F_iv))
  lo_str, hi_str = format_outward_decimal(S_iv[0], S_iv[1], B, OUT_DECIMALS)
  w_exact = Fraction(hi_str) - Fraction(lo_str)
  print(f"# Certified E1 Extreme Stokes Wave (Sole author: Samuil Petkov)", file=sys.stderr)
  print(f"#   eps_primal <= {eps_global / ONE:.4e}, r <= {r_hi / ONE:.4e}", file=sys.stderr)
  print(f"#   contraction: crest={crest_row_contr:.4f}, mesh_max={max_row_contr:.4f} (< 0.92)", file=sys.stderr)
  print(f"#   E_lin <= {E_lin / ONE:.4e}, E_nl <= {E_nl / ONE:.4e}, width = {float(w_exact):.4e}", file=sys.stderr)
  print(json.dumps({"interval": [lo_str, hi_str]}))
if __name__ == "__main__":
  main()
