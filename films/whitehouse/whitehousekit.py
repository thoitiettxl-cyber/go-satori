"""Procedural White House long-form documentary kit: architecture, power charts, cyber networks, money and law."""
import math
import numpy as np, cv2
from db import W, H
from db.paint import f32, fbm
from films.trump.trumpkit import gradient, finish_frame, poly, ellipse, line, text, caption, card_text, crowd, graph, headline, trump_full, C8


def whitehouse(im, cx=960, y=720, s=1.0, scaffold=0.0, crane=0.0, dark=False):
    wall = '#d8d2c6' if not dark else '#9b98a0'; ink = '#07050a'
    ellipse(im, cx, y + 175 * s, 520 * s, 55 * s, '#050508', '#050508', 0, alpha=.45)
    poly(im, [(cx - 500*s, y + 145*s), (cx + 500*s, y + 145*s), (cx + 480*s, y - 80*s), (cx - 480*s, y - 80*s)], wall, ink, int(5*s))
    poly(im, [(cx - 170*s, y - 80*s), (cx, y - 195*s), (cx + 170*s, y - 80*s)], '#e8e2d5' if not dark else '#aaa7ad', ink, int(5*s))
    poly(im, [(cx - 190*s, y - 78*s), (cx + 190*s, y - 78*s), (cx + 175*s, y - 48*s), (cx - 175*s, y - 48*s)], '#c9c0af', ink, int(4*s))
    for i in range(8):
        x = cx - 315*s + i * 90*s
        poly(im, [(x - 18*s, y + 125*s), (x + 18*s, y + 125*s), (x + 14*s, y - 45*s), (x - 14*s, y - 45*s)], '#f0eadf' if not dark else '#bab7bd', ink, int(3*s))
        line(im, x - 18*s, y - 45*s, x + 18*s, y - 45*s, ink, int(3*s))
    for i in range(12):
        x = cx - 440*s + i * 80*s
        poly(im, [(x - 16*s, y + 20*s), (x + 16*s, y + 20*s), (x + 16*s, y + 78*s), (x - 16*s, y + 78*s)], '#26314d', ink, int(2*s))
    # flag and central door
    line(im, cx, y - 195*s, cx, y - 270*s, ink, int(4*s))
    poly(im, [(cx, y - 270*s), (cx + 92*s, y - 252*s), (cx, y - 232*s)], '#a91828', ink, int(2*s))
    poly(im, [(cx - 45*s, y + 145*s), (cx + 45*s, y + 145*s), (cx + 35*s, y + 35*s), (cx - 35*s, y + 35*s)], '#171923', ink, int(3*s))
    if scaffold:
        x0 = cx + 350*s; x1 = cx + 790*s
        poly(im, [(x0, y + 145*s), (x1, y + 145*s), (x1 - 35*s, y - 30*s), (x0 + 10*s, y - 30*s)], '#8b7560', ink, int(4*s), .82)
        for k in range(6):
            x = x0 + k * 82*s
            line(im, x, y + 145*s, x + 35*s, y - 30*s, '#d8b25a', int(3*s))
            line(im, x, y - 30*s, x + 62*s, y + 145*s, '#d8b25a', int(2*s))
        if crane:
            bx = x0 + 250*s; by = y - 240*s
            line(im, bx, y + 145*s, bx, by, '#d8b25a', int(7*s))
            line(im, bx - 180*s, by, bx + 160*s, by, '#d8b25a', int(6*s))
            line(im, bx + 90*s, by, bx + 90*s, by + 170*s + 25*math.sin(crane), '#e8e0d4', int(2*s))
            poly(im, [(bx + 60*s, by + 170*s + 25*math.sin(crane)), (bx + 120*s, by + 170*s + 25*math.sin(crane)), (bx + 112*s, by + 195*s + 25*math.sin(crane)), (bx + 68*s, by + 195*s + 25*math.sin(crane))], '#59606d', ink, int(3*s))


def staffer(im, x, y, s=1.0, kind='miller', pose='point', alpha=1.0):
    skin = {'miller':'#c99778','woman':'#c88966','cyber':'#b98968','trump':'#d99a68'}.get(kind, '#c99778')
    hair = {'miller':'#3a3330','woman':'#5a321e','cyber':'#26211f','trump':'#e6b64d'}.get(kind, '#3a3330')
    suit = '#11131c'
    ellipse(im, x, y + 4*s, 62*s, 14*s, '#050508', '#050508', 0, alpha=.5*alpha)
    poly(im, [(x-45*s,y),(x-34*s,y-120*s),(x+34*s,y-120*s),(x+45*s,y)], suit, '#07050a', int(4*s), alpha)
    poly(im, [(x-14*s,y-118*s),(x+14*s,y-118*s),(x+9*s,y-55*s),(x,y-42*s),(x-9*s,y-55*s)], '#f0ede8', '#07050a', int(2*s), alpha)
    line(im, x, y-114*s, x, y-55*s, '#7d1622', int(8*s))
    ellipse(im, x, y-158*s, 33*s, 40*s, skin, '#07050a', int(4*s), alpha=alpha)
    if kind == 'miller':
        cv2.ellipse(im, (int(x), int(y-181*s)), (int(31*s), int(18*s)), 0, 180, 360, C8(hair), -1, cv2.LINE_AA)
    elif kind == 'woman':
        ellipse(im, x, y-176*s, 38*s, 25*s, hair, '#07050a', int(3*s), alpha=alpha)
    else:
        poly(im, [(x-32*s,y-176*s),(x-8*s,y-198*s),(x+31*s,y-178*s),(x+25*s,y-165*s),(x-25*s,y-164*s)], hair, '#07050a', int(3*s), alpha)
    line(im, x-18*s, y-160*s, x-5*s, y-160*s, '#080608', int(3*s)); line(im, x+5*s, y-160*s, x+18*s, y-160*s, '#080608', int(3*s))
    line(im, x-12*s, y-138*s, x+12*s, y-138*s, '#4a1214', int(3*s))
    if pose == 'point':
        line(im, x+34*s, y-104*s, x+92*s, y-138*s, suit, int(16*s)); ellipse(im, x+96*s, y-140*s, 10*s, 9*s, skin, '#07050a', int(2*s))
    else:
        line(im, x+34*s, y-104*s, x+48*s, y-20*s, suit, int(16*s))
    line(im, x-34*s, y-104*s, x-48*s, y-20*s, suit, int(16*s))


def network(im, cx, cy, s, f, outages=0, shield=False):
    pts=[]
    for i in range(18):
        a=i*2*math.pi/18 + .12*math.sin(f*.03+i)
        r=(150 + 75*(i%3))*s
        x=cx+math.cos(a)*r; y=cy+math.sin(a)*r*.68
        pts.append((x,y))
    for i,p in enumerate(pts):
        for j in ((i+5)%18,(i+7)%18): line(im,p[0],p[1],pts[j][0],pts[j][1],'#31556d',2)
    for i,(x,y) in enumerate(pts):
        bad=outages and i%5==outages%5
        col='#ff4058' if bad else '#71ffb2'
        ellipse(im,x,y,(12+3*math.sin(f*.2+i))*s,(12+3*math.sin(f*.2+i))*s,col,'#07130c',2)
    ellipse(im,cx,cy,72*s,72*s,'#10251b','#6eff9a',4)
    text(im,'GOV',cx,cy+10*s,.7*s,'#94ffbd',2,True)
    if shield:
        poly(im,[(cx,cy-125*s),(cx+78*s,cy-85*s),(cx+62*s,cy+45*s),(cx,cy+100*s),(cx-62*s,cy+45*s),(cx-78*s,cy-85*s)],'#102a63','#94ffbd',4,.45)


def documents(im, x, y, s, f, count=6, seal=False):
    for i in range(count):
        xx=x+(i%3)*190*s-190*s+8*math.sin(f*.05+i); yy=y+(i//3)*180*s-90*s
        poly(im,[(xx-75*s,yy-65*s),(xx+75*s,yy-65*s),(xx+75*s,yy+65*s),(xx-75*s,yy+65*s)],'#e7dcc8','#07050a',int(3*s))
        for k in range(5): line(im,xx-52*s,yy-34*s+k*15*s,xx+52*s,yy-34*s+k*15*s,'#5d5b61',max(1,int(2*s)))
        if seal: ellipse(im,xx+38*s,yy+35*s,18*s,18*s,'#b80f22','#7d1622',2)


def moneybag(im,x,y,s,f,label='$'):
    ellipse(im,x,y+55*s,54*s,15*s,'#050508','#050508',0,alpha=.4)
    cv2.ellipse(im,(int(x),int(y)),(int(58*s),int(72*s)),0,0,360,C8('#3d2b16'),-1,cv2.LINE_AA)
    cv2.ellipse(im,(int(x),int(y)),(int(58*s),int(72*s)),0,0,360,C8('#07050a'),int(4*s),cv2.LINE_AA)
    line(im,x-30*s,y-55*s,x+30*s,y-55*s,'#d8b25a',int(8*s))
    text(im,label,x,y+20*s,1.2*s,'#f4c451',int(3*s),True)


def court(im,cx,y,s,f):
    poly(im,[(cx-430*s,y+130*s),(cx+430*s,y+130*s),(cx+390*s,y-20*s),(cx-390*s,y-20*s)],'#d8d2c6','#07050a',int(5*s))
    poly(im,[(cx-360*s,y-20*s),(cx,y-180*s),(cx+360*s,y-20*s)],'#e8e2d5','#07050a',int(5*s))
    for i in range(6):
        x=cx-250*s+i*100*s
        poly(im,[(x-20*s,y+115*s),(x+20*s,y+115*s),(x+15*s,y-5*s),(x-15*s,y-5*s)],'#f0eadf','#07050a',int(3*s))
    # scales
    line(im,cx,y-125*s,cx,y+20*s,'#d8b25a',int(5*s)); line(im,cx-110*s,y-80*s,cx+110*s,y-80*s,'#d8b25a',int(4*s))
    for side in (-1,1):
        xx=cx+side*110*s; yy=y-80*s+10*math.sin(f*.08+side)
        line(im,xx,y-80*s,xx-28*s,yy+55*s,'#d8b25a',2); line(im,xx,y-80*s,xx+28*s,yy+55*s,'#d8b25a',2)
        ellipse(im,xx,yy+62*s,40*s,12*s,'#d8b25a','#07050a',2)


def press_room(im,f):
    poly(im,[(260,760),(1660,760),(1770,1080),(150,1080)],'#17213a','#07050a',0)
    for i in range(7):
        x=360+i*200; ellipse(im,x,770+18*math.sin(f*.12+i),55,18,'#050508','#050508',0,alpha=.45)
        poly(im,[(x-35,790),(x+35,790),(x+22,690),(x-22,690)],'#11131c','#07050a',3)
        ellipse(im,x,660,24,29,'#c99778','#07050a',3)
    whitehouse(im,960,570,.55,dark=True)
    poly(im,[(820,780),(1100,780),(1070,930),(850,930)],'#4b2d17','#d8b25a',5)
    text(im,'THE WHITE HOUSE',960,830,.65,'#f4c451',2,True)


def beam_scene(im,f,u):
    im2=gradient('#160b07','#4f240d',2,.04)
    im[:]=im2
    for k in range(8):
        x=220+k*210+18*math.sin(f*.05+k)
        line(im,x,130,x+120,1000,'#59606d',16)
        line(im,x,130,x+120,1000,'#d8b25a',3)
    for k in range(5):
        y=180+k*155+8*math.sin(f*.08+k)
        line(im,120,y,1800,y+35,'#59606d',13)
    whitehouse(im,650,800,.72,scaffold=1,crane=f*.08)
    text(im,'FINAL STEEL BEAM',1250,300,1.3,'#f4c451',3,True)
    text(im,'Nov. 4, 2026',1250,360,.7,'#e8e0d4',2,True)


def org_scene(im,f,u,mode=' hierarchy'):
    cx,cy=960,500
    # central nodes connect toward one gatekeeper
    nodes=[]
    labels=['POTUS','COS','POLICY','COMMS','CABINET','CYBER','NSC','PRESS']
    for i,l in enumerate(labels):
        a=-math.pi/2+i*2*math.pi/len(labels); r=260 if i else 0
        x=cx+math.cos(a)*r; y=cy+math.sin(a)*r*.63
        nodes.append((x,y,l))
    for i,(x,y,l) in enumerate(nodes):
        if i: line(im,x,y,cx,cy,'#d8b25a' if mode=='hierarchy' else '#5d5b61',4 if mode=='hierarchy' else 2)
    for i,(x,y,l) in enumerate(nodes):
        col='#a91828' if l=='COS' else '#102a63' if l=='POTUS' else '#1c263d'
        ellipse(im,x,y,58,42,col,'#d8b25a',3)
        text(im,l,x,y+7,.45,'#f4efe8',1,True)
    staffer(im,1450,890,1.15,'miller','point',.95)
    staffer(im,520,900,1.05,'woman','neutral',.55)


def scene_draw(kind,f,shotnum):
    u=f/239.
    if kind=='beam': beam_scene(im:=np.zeros((H,W,3),np.uint8),f,u); return im
    themes={'rebuke':('#07050b','#3b101c'),'miller':('#050817','#17213a'),'outage':('#04110a','#301018'),'cyber':('#020a10','#0b382e'),'palace':('#160b07','#4f240d'),'money':('#090608','#3a2607'),'court':('#080914','#252b45'),'machine':('#080914','#303013')}
    th='rebuke' if kind in ('midterm','beam','spectacle') else 'miller' if kind in ('org','memo','gatekeeper') else 'outage' if kind in ('networkdown','cyberout','replacement') else 'cyber' if kind in ('cyberforce','infrastructure','ai') else 'palace' if kind in ('eastwing','donors','construction') else 'money' if kind in ('moneyflow','opaque','donorwall') else 'court' if kind in ('supreme','trust','law') else 'machine'
    im=gradient(*themes[th],seed=200+shotnum,noise=.04)
    if kind=='midterm':
        whitehouse(im,960,770,.86,dark=True); graph(im,330,300,1250,280,f,False,'#ff526d'); text(im,'MIDTERM REBUKE',960,180,1.7,'#ff8496',4,True)
    elif kind=='spectacle':
        whitehouse(im,960,800,.9,scaffold=1,crane=f*.07); crowd(im,930,36,3,1,f); text(im,'THE SHOW GOES UP',960,155,1.5,'#f4c451',3,True)
    elif kind in ('org','memo','gatekeeper'):
        org_scene(im,f,u,'hierarchy' if kind!='memo' else 'loose')
        if kind=='memo': documents(im,1340,410,.72,f,2,True)
        if kind=='gatekeeper':
            for x in (760,960,1160): poly(im,[(x-45,640),(x+45,640),(x+45,720),(x-45,720)],'#171923','#d8b25a',3)
            text(im,'BADGE',960,695,.6,'#f4c451',2,True)
    elif kind in ('networkdown','cyberout','replacement'):
        network(im,960,510,1.35,f,outages=2 if kind!='replacement' else 1)
        if kind=='replacement':
            staffer(im,620,900,1.0,'cyber','neutral',.75); staffer(im,1300,900,1.05,'woman','point',.95)
        if kind=='cyberout':
            for i in range(4): headline(im,330+i*420,240+40*math.sin(f*.1+i),.9,['OUTAGE','BREACH','PATCH','AI'][i],.05*math.sin(f*.07+i))
    elif kind in ('cyberforce','infrastructure','ai'):
        network(im,960,520,1.4,f,shield=True)
        if kind=='infrastructure':
            for i in range(5): poly(im,[(300+i*270,820),(370+i*270,820),(385+i*270,940),(285+i*270,940)],'#26314d','#6eff9a',3)
        if kind=='ai': text(im,'SUPER INTELLIGENCE FORCE',960,205,1.0,'#94ffbd',3,True)
    elif kind in ('eastwing','construction','donors'):
        whitehouse(im,960,790,1.0,scaffold=1,crane=f*.06)
        if kind=='eastwing': text(im,'EAST WING / DEMOLISHED',960,170,1.4,'#f4c451',3,True)
        if kind=='construction': text(im,'BALLROOM + BELOW-GROUND INSTALLATION',960,175,.9,'#f4c451',2,True)
        if kind=='donors':
            for i in range(5): moneybag(im,350+i*300,250+25*math.sin(f*.1+i),.65,f)
    elif kind in ('moneyflow','opaque','donorwall'):
        for i in range(4): moneybag(im,430+i*340,520+30*math.sin(f*.08+i),1.0,f,'$')
        for i in range(3): line(im,480+i*340,590,760+i*220,780,'#f4c451',5)
        whitehouse(im,960,890,.65,dark=True)
        if kind=='opaque': card_text(im,['WHO PAID?','$300,000,000'],'#f4c451')
        if kind=='donorwall':
            for i,n in enumerate(['PALANTIR','MICROSOFT','PRIVATE DONORS','NPS ACCOUNT']): text(im,n,400+(i%2)*1120,240+(i//2)*120,.65,'#e8e0d4',2,True)
    elif kind in ('supreme','trust','law'):
        court(im,960,640,1.05,f)
        if kind=='trust': documents(im,1420,400,.65,f,2,True)
        if kind=='supreme': text(im,'OUTSIDE JUDICIAL SUPERINTENDENCE?',960,170,.85,'#f4c451',2,True)
    elif kind=='orders':
        documents(im,960,500,1.15,f,6,True); text(im,'290+ EXECUTIVE ORDERS',960,185,1.35,'#f4c451',3,True)
    elif kind=='market':
        text(im,'INSTABILITY MARKET',960,180,1.3,'#9db6e8',3,True); graph(im,350,430,1220,300,f,False,'#ff526d')
        for i,(a,b) in enumerate([('MULLIN 18%','before 2027'),('PRESS SEC 38%','by Dec 31'),('LUTNICK 62%','before 2028')]): text(im,a,450+i*510,850,.65,'#78ff9a',2,True); text(im,b,450+i*510,890,.38,'#c8d5f0',1,True)
    elif kind=='press':
        press_room(im,f)
    elif kind=='final':
        whitehouse(im,960,800,1.05,scaffold=1,crane=f*.04,dark=False); network(im,960,390,.7,f,shield=True); text(im,'THE HOUSE BEING REBUILT',960,145,1.25,'#f4c451',3,True)
        for j,src in enumerate(['SOURCES: SEMAFOR / MS NOW / AXIOS / AP / WASHINGTON POST','CBS / SCOTUSBLOG / SUPREME COURT / WHITE HOUSE','COMMUNITY: REDDIT / HACKER NEWS / POLYMARKET / GITHUB']):
            text(im,src,960,205+j*38,.38,'#b9b6c8',1,True)
    else:
        whitehouse(im,960,800,.9); text(im,kind.upper(),960,190,1.2,'#f4c451',3,True)
    return im

CHAPTERS=[
('midterm','The rebuke arrives.'),('beam','A beam rises while the party falls.'),('spectacle','Spectacle answers defeat.'),('press','The briefing frame: strength, deals, control.'),('orders','Executive power becomes the governing language.'),('market','The market starts pricing instability.'),
('org','Miller draws the new chart.'),('memo','The memo decides which jobs vanish.'),('gatekeeper','Access itself becomes policy.'),('org','Every road returns to the chief of staff.'),('memo','Wiles-era staff move out or sideways.'),('gatekeeper','Trump hates gatekeepers. Miller builds one anyway.'),
('networkdown','The first crisis is not ideological. It is technical.'),('cyberout','Outages ripple through businesses and agencies.'),('replacement','Cairncross out. Davies in.'),('replacement','The Wiles network keeps thinning.'),('networkdown','The patch cycle becomes a legitimacy test.'),('cyberout','The state admits the machine is fragile.'),
('cyberforce','The answer is a bigger cyber state.'),('infrastructure','500 engineers. CISA expansion. New command lines.'),('ai','A Super Intelligence Force enters the White House.'),('cyberforce','The cyber directorate moves closer to the Oval.'),('infrastructure','Modernization and control share the same circuit.'),('ai','Competence and power become hard to separate.'),
('eastwing','The East Wing is already gone.'),('construction','Below: military installation. Above: ballroom.'),('construction','Private money passes through public machinery.'),('donors','The donor list becomes the second blueprint.'),('beam','The beam is signed like a bill.'),('construction','Architecture turns into a theory of power.'),
('moneyflow','Three hundred million dollars moves in the dark.'),('opaque','The administration declines to name the source.'),('donorwall','Corporate names appear around the edges.'),('moneyflow','Donations become access without a signature.'),('opaque','Opacity is not a footnote. It is the story.'),('donorwall','The house is public. The money is not.'),
('supreme','The fight reaches the Supreme Court.'),('trust','Historic preservation asks who authorized the demolition.'),('law','The government says build outside judicial superintendence.'),('court','The case is about procedure and power.'),('press','The White House calls it restoration.'),('final','The house is being rebuilt in every sense.')]
KINDS=[q[0] for q in CHAPTERS]; CAPTIONS=[q[1] for q in CHAPTERS]

def render_shot(sid,f):
    idx=int(sid[1:])-1; kind=KINDS[idx]
    im=scene_draw(kind,f,idx+1)
    caption(im,CAPTIONS[idx],'Animated dramatization - not real footage' if idx in (0,41) else None)
    flash=.16 if f==0 and idx%6==0 else 0
    shake={'networkdown':2.0,'cyberout':1.8,'moneyflow':1.2,'beam':1.2}.get(kind,.55)
    zoom={'final':.0018,'org':.001,'moneyflow':.0012,'cyberforce':.001}.get(kind,.00045)
    return finish_frame(im,f,flash=flash,shake=shake,zoom=zoom)
