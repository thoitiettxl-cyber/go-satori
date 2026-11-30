"""Procedural coming-of-age motion-comic kit: chibi host, companion, icons, bubbles and simple rooms.
Everything is drawn in code at 1920x1080; no bitmap inputs."""
import math
import numpy as np, cv2
from db import W,H
from db.paint import fbm
from films.trump.trumpkit import C8, finish_frame, poly, ellipse, line, text

INK='#161219'; PINK='#ee4f83'; PINK2='#ff8aaa'; SKIN='#ffd2a6'; YELLOW='#f4c34f'; PURPLE='#6c3e91'; BLUE='#55a9d6'; RED='#df4940'; GREEN='#64b87a'; PAPER='#efe0bd'; WHITE='#fafafa'; GREY='#d9d9d5'; DARK='#30323a'


def rgb(h): return C8(h)
def box(im,x0,y0,x1,y1,col,linecol=INK,lw=4,alpha=1): poly(im,[(x0,y0),(x1,y0),(x1,y1),(x0,y1)],col,linecol,lw,alpha)
def rrbox(im,x0,y0,x1,y1,col,linecol=INK,lw=4):
    # rounded rectangle assembled from one rectangle and four circles
    r=min(28,(x1-x0)//5,(y1-y0)//5)
    cv2.rectangle(im,(int(x0+r),int(y0)),(int(x1-r),int(y1)),rgb(col),-1,cv2.LINE_AA)
    cv2.rectangle(im,(int(x0),int(y0+r)),(int(x1),int(y1-r)),rgb(col),-1,cv2.LINE_AA)
    for cx in (x0+r,x1-r):
        for cy in (y0+r,y1-r): ellipse(im,cx,cy,r,r,col,col,0)
    if lw:
        cv2.rectangle(im,(int(x0+r),int(y0)),(int(x1-r),int(y1)),rgb(linecol),lw,cv2.LINE_AA)
        cv2.rectangle(im,(int(x0),int(y0+r)),(int(x1),int(y1-r)),rgb(linecol),lw,cv2.LINE_AA)

def bg(seed=0,paper=False):
    top='#f7f4ee' if paper else '#fbfbfb'; bot='#eadfca' if paper else '#eeeeea'
    a=np.array(C8(top),np.float32); b=np.array(C8(bot),np.float32)
    yy=np.linspace(0,1,H,dtype=np.float32)[:,None,None]
    im=(a*(1-yy)+b*yy).astype(np.uint8); im=np.repeat(im,W,axis=1)
    n=fbm(H,W,(120,40),seed=seed)
    return np.clip(im*(1+.004*n[...,None]),0,255).astype(np.uint8)

def finish_flat(im,f,flash=0.0,shake=0.0,zoom=0.0):
    # keep the white paper clean: only the camera move, no cloudy luminance noise
    if zoom or shake:
        z=1+zoom*f/80.; dx=shake*math.sin(f*.37)+2*math.sin(f*.11); dy=shake*math.cos(f*.31)+1.5*math.cos(f*.13)
        M=np.float32([[z,0,(1-z)*W/2+dx],[0,z,(1-z)*H/2+dy]])
        im=cv2.warpAffine(im,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    out=im.astype(np.float32)/255.
    if flash>0: out=out+(np.ones_like(out)-out)*min(1,flash)
    return np.clip(out,0,1.15).astype(np.float32)

def shadow(im,x,y,rx,alpha=.16): ellipse(im,x,y,rx,rx*.18,'#777777','#777777',0,alpha=alpha)

def host(im,x,y,s=1.0,expr='talk',pose='open',f=0,alpha=1.0):
    s*=1.12
    bob=4*math.sin(f*.12)
    y+=bob
    shadow(im,x,y+118*s,82*s,.22*alpha)
    # legs and shoes
    line(im,x-20*s,y+72*s,x-25*s,y+115*s,INK,int(11*s)); line(im,x+20*s,y+72*s,x+25*s,y+115*s,INK,int(11*s))
    ellipse(im,x-30*s,y+119*s,21*s,10*s,'#30323a',INK,int(3*s)); ellipse(im,x+30*s,y+119*s,21*s,10*s,'#30323a',INK,int(3*s))
    # torso / sash
    poly(im,[(x-58*s,y+78*s),(x-45*s,y-12*s),(x+45*s,y-12*s),(x+58*s,y+78*s)],YELLOW,INK,int(5*s),alpha)
    poly(im,[(x-38*s,y-5*s),(x+42*s,y+69*s),(x+25*s,y+78*s),(x-48*s,y+9*s)],PURPLE,PURPLE,0,alpha)
    # arms
    if pose=='point':
        line(im,x+43*s,y+8*s,x+112*s,y-34*s,SKIN,int(15*s)); ellipse(im,x+117*s,y-36*s,13*s,12*s,SKIN,INK,int(3*s))
        line(im,x-43*s,y+8*s,x-70*s,y+58*s,SKIN,int(15*s))
    elif pose=='think':
        line(im,x+43*s,y+8*s,x+66*s,y-48*s,SKIN,int(15*s)); ellipse(im,x+68*s,y-53*s,13*s,12*s,SKIN,INK,int(3*s))
        line(im,x-43*s,y+8*s,x-65*s,y+53*s,SKIN,int(15*s))
    elif pose=='write':
        line(im,x+43*s,y+8*s,x+86*s,y+44*s,SKIN,int(15*s)); line(im,x+85*s,y+43*s,x+118*s,y+55*s,INK,int(4*s))
        line(im,x-43*s,y+8*s,x-70*s,y+48*s,SKIN,int(15*s))
    else:
        line(im,x+43*s,y+8*s,x+83*s,y+38*s+7*math.sin(f*.18),SKIN,int(15*s))
        line(im,x-43*s,y+8*s,x-83*s,y+38*s-7*math.sin(f*.18),SKIN,int(15*s))
    # head
    ellipse(im,x,y-80*s,53*s,62*s,SKIN,INK,int(5*s),alpha=alpha)
    # pink angular hair cap
    pts=[(x-57*s,y-101*s),(x-36*s,y-141*s),(x+10*s,y-150*s),(x+50*s,y-129*s),(x+55*s,y-96*s),(x+35*s,y-108*s),(x+22*s,y-89*s),(x-5*s,y-110*s),(x-29*s,y-90*s)]
    poly(im,pts,PINK,INK,int(4*s),alpha)
    # ears, eyes, brows
    ellipse(im,x-55*s,y-77*s,10*s,16*s,SKIN,INK,int(3*s)); ellipse(im,x+55*s,y-77*s,10*s,16*s,SKIN,INK,int(3*s))
    ey=-80*s
    if expr in ('calm','happy','smile'):
        line(im,x-27*s,ey,x-11*s,ey+4*s,INK,int(4*s)); line(im,x+11*s,ey+4*s,x+27*s,ey,INK,int(4*s))
    elif expr=='angry':
        line(im,x-32*s,ey-14*s,x-10*s,ey-3*s,INK,int(5*s)); line(im,x+10*s,ey-3*s,x+32*s,ey-14*s,INK,int(5*s))
        ellipse(im,x-20*s,ey+9*s,5*s,8*s,INK,INK,0); ellipse(im,x+20*s,ey+9*s,5*s,8*s,INK,INK,0)
    else:
        ellipse(im,x-21*s,ey+5*s,5*s,8*s,INK,INK,0); ellipse(im,x+21*s,ey+5*s,5*s,8*s,INK,INK,0)
        line(im,x-33*s,ey-13*s,x-11*s,ey-16*s,INK,int(3*s)); line(im,x+11*s,ey-16*s,x+33*s,ey-13*s,INK,int(3*s))
    # mouth
    if expr in ('happy','smile','talk'):
        cv2.ellipse(im,(int(x),int(y-49*s)),(int(16*s),int(12*s)),0,0,180,rgb(INK),int(4*s),cv2.LINE_AA)
    elif expr=='angry':
        poly(im,[(x-17*s,y-55*s),(x+17*s,y-55*s),(x+10*s,y-39*s),(x-10*s,y-39*s)],'#5c1720',INK,int(3*s))
    elif expr=='shout':
        ellipse(im,x,y-47*s,14*s,18*s,'#5c1720',INK,int(3*s))
    else: line(im,x-13*s,y-48*s,x+13*s,y-48*s,INK,int(4*s))

def companion(im,x,y,s=1.0,f=0,pose='sit'):
    # small horned red dragon-like companion, deliberately simpler than the reference mascot
    y+=5*math.sin(f*.1+1)
    shadow(im,x,y+75*s,70*s)
    ellipse(im,x,y,56*s,67*s,'#d94a45',INK,int(5*s))
    ellipse(im,x,y+15*s,34*s,41*s,'#f0b266',INK,int(3*s))
    for side in (-1,1):
        poly(im,[(x+side*26*s,y-54*s),(x+side*48*s,y-115*s),(x+side*60*s,y-54*s)],'#efe7d3',INK,int(4*s))
        ellipse(im,x+side*19*s,y-8*s,6*s,9*s,INK,INK,0)
    line(im,x-16*s,y+18*s,x+16*s,y+18*s,INK,int(4*s))
    line(im,x+52*s,y+30*s,x+105*s,y+66*s+8*math.sin(f*.2),'#d94a45',int(12*s))
    ellipse(im,x+109*s,y+70*s+8*math.sin(f*.2),13*s,10*s,'#d94a45',INK,int(3*s))

def bubble(im,x,y,w,h,txt='',tailx=0,taily=0):
    ellipse(im,x,y,w/2,h/2,WHITE,INK,4)
    if tailx or taily: poly(im,[(x-w*.025,y+h*.34),(x+w*.025,y+h*.35),(tailx,taily)],WHITE,INK,3)
    if txt: text(im,txt,x,y+13,.72,INK,1,True)

def title_card(im,num,title,group=''):
    if num: text(im,f'#{num}: {title}',960,90,1.08,INK,2,True)
    else: text(im,title,960,105,1.45,INK,3,True)
    if group: text(im,group,960,150,.5,'#777777',1,True)

def caption_bar(im,cap):
    box(im,150,944,1770,1056,'#111111','#111111',0,.72)
    text(im,cap,960,999,.62,'#fff4d7',2,True)

def person_simple(im,x,y,s,color=BLUE,f=0):
    ellipse(im,x,y-55*s,28*s,34*s,SKIN,INK,int(4*s))
    poly(im,[(x-38*s,y+58*s),(x-28*s,y-14*s),(x+28*s,y-14*s),(x+38*s,y+58*s)],color,INK,int(4*s))
    ellipse(im,x-13*s,y-60*s,4*s,6*s,INK,INK,0); ellipse(im,x+13*s,y-60*s,4*s,6*s,INK,INK,0)
    line(im,x-10*s,y-39*s,x+10*s,y-39*s,INK,int(3*s))

def icon_crowd(im,f):
    for i in range(7):
        x=780+(i%4)*150; y=430+(i//4)*180
        person_simple(im,x,y,.72,[BLUE,GREEN,'#b96fbd','#e6a34d'][i%4],f)
        if i in (1,5): line(im,x-45,y-115,x+45,y-15,RED,7)
    host(im,520,780,.9,'calm','think',f)
    bubble(im,1140,270,500,150,'NOT FOR EVERYONE',600,690)

def icon_listen(im,f):
    host(im,520,770,.95,'talk','open',f)
    person_simple(im,1260,740,1.1,GREEN,f)
    ellipse(im,1030,430,150,210,WHITE,INK,7); ellipse(im,1030,430,82,122,'#e9b995',INK,5)
    for i in range(4):
        r=190+i*45; cv2.ellipse(im,(1030,430),(r,int(r*1.2)),0,-45,45,rgb(BLUE),5,cv2.LINE_AA)
    bubble(im,1260,245,430,125,'I AM LISTENING',1210,650)

def icon_meet(im,f):
    host(im,590,770,.95,'smile','open',f)
    person_simple(im,1260,760,1.05,'#e6a34d',f)
    line(im,720,690,1120,690,SKIN,13)
    ellipse(im,720,690,16,13,SKIN,INK,3); ellipse(im,1120,690,16,13,SKIN,INK,3)
    bubble(im,960,310,500,140,'XIN CHAO',960,610)

def icon_debate(im,f):
    host(im,480,790,.82,'angry','point',f); companion(im,1430,745,1.0,f)
    for x in (470,1420): box(im,x-190,675,x+190,835,'#c9d6df',INK,5); text(im,'PODIUM',x,765,.5,INK,1,True)
    # balance scale
    line(im,960,310,960,600,INK,8); line(im,790,370,1130,370,INK,6)
    for side in (-1,1):
        x=960+side*170; line(im,x,370,x-45,500,INK,3); line(im,x,370,x+45,500,INK,3); ellipse(im,x,510,70,20,YELLOW,INK,4)
    text(im,'CIVIL ARGUMENT',960,200,.65,INK,2,True)

def icon_feedback(im,f):
    host(im,520,770,.95,'talk','point',f)
    # lightbulb plus wrench
    ellipse(im,1210,430,140,160,'#ffe27a',INK,7)
    box(im,1140,570,1280,650,GREY,INK,5)
    for i in range(8):
        a=i*math.pi/4; line(im,1210+185*math.cos(a),430+185*math.sin(a),1210+235*math.cos(a),430+235*math.sin(a),'#e7bd3e',5)
    line(im,1000,760,1270,820,'#64717b',24); ellipse(im,1295,823,58,45,'#64717b',INK,5)
    bubble(im,1220,225,520,130,'PROBLEM + FIX',670,680)

def icon_stage(im,f):
    # curtains, audience and speaker
    poly(im,[(0,0),(310,0),(210,1080),(0,1080)],'#a3273c',INK,0); poly(im,[(1920,0),(1610,0),(1710,1080),(1920,1080)],'#a3273c',INK,0)
    box(im,350,740,1570,960,'#7b4b32',INK,5)
    host(im,960,650,1.05,'talk','open',f)
    for i in range(9): ellipse(im,470+i*125,920,42,36,['#384b63','#67523d','#3e6651'][i%3],INK,3)
    ellipse(im,960,230,230,58,'#ffe59a','#ffe59a',0,.4)

def icon_bridge(im,f):
    host(im,460,795,.82,'calm','open',f); companion(im,1450,780,.85,f)
    # broken cliff and bridge being tied
    poly(im,[(260,820),(750,820),(650,1080),(250,1080)],'#8d806c',INK,4)
    poly(im,[(1160,820),(1660,820),(1670,1080),(1260,1080)],'#8d806c',INK,4)
    for i in range(7):
        x0=700+i*75; y0=790+28*math.sin(i/6*math.pi)
        box(im,x0,y0,x0+58,y0+28,'#b98b55',INK,3)
    line(im,690,770,1240,770,'#7b5638',7); line(im,690,835,1240,835,'#7b5638',7)
    text(im,'REPAIR THE BRIDGE',960,210,.7,INK,2,True)

def icon_help(im,f):
    host(im,580,795,.85,'talk','open',f)
    # hand reaching down
    line(im,1170,260,1020,580,SKIN,38); ellipse(im,995,620,55,70,SKIN,INK,5)
    for i in range(4): line(im,990+i*20,585,955+i*18,665,SKIN,13)
    # life ring
    ellipse(im,1350,730,120,120,'#f2f2f2',INK,7); ellipse(im,1350,730,62,62,'#f7f7f7',INK,5)
    for a in range(4):
        aa=a*math.pi/2; line(im,1350+65*math.cos(aa),730+65*math.sin(aa),1350+115*math.cos(aa),730+115*math.sin(aa),RED,22)
    bubble(im,1060,230,430,115,'CAN YOU HELP?',690,680)

def icon_thanks(im,f):
    host(im,590,790,.9,'smile','open',f); companion(im,1280,790,.8,f)
    # flower gift
    line(im,960,720,960,510,GREEN,8)
    for i in range(6):
        a=i*math.pi/3; ellipse(im,960+50*math.cos(a),490+50*math.sin(a),34,22,'#ff7aa6',INK,3)
    ellipse(im,960,490,28,28,YELLOW,INK,3)
    bubble(im,1050,270,420,120,'CAM ON',740,680)

def icon_swim(im,f):
    box(im,0,500,W,H,'#7fd0d7','#7fd0d7',0)
    for i in range(16):
        y=540+i*35
        for x in range(-80,W+100,180): line(im,x+((f+i*37)%90),y,x+70+((f+i*37)%90),y,'#c9f2ee',3)
    host(im,900,640,.8,'calm','open',f)
    # swim cap/goggles and lane rope
    ellipse(im,900,540,58,34,BLUE,INK,4); line(im,850,535,950,535,INK,7)
    for x in range(0,W,150): ellipse(im,x+(f*2%150),500,20,20,RED,WHITE,3)
    text(im,'LEARN TO SWIM',960,190,.85,INK,2,True)

def icon_repair(im,f):
    host(im,590,790,.88,'talk','write',f)
    # simple house, toilet, wrench
    poly(im,[(970,400),(1340,400),(1340,790),(970,790)],'#e5dcc8',INK,5)
    poly(im,[(930,410),(1155,245),(1380,410)],'#b85d4b',INK,5)
    ellipse(im,1170,610,90,72,'#f2f0df',INK,5); box(im,1100,645,1240,770,'#f2f0df',INK,5)
    line(im,1360,600,1490,720,'#687580',20); ellipse(im,1505,735,50,38,'#687580',INK,5)

def icon_cook(im,f):
    host(im,570,790,.88,'smile','write',f)
    # pan, egg, rice cooker
    ellipse(im,1160,650,210,80,'#333942',INK,6); ellipse(im,1160,635,165,55,'#4d5660',INK,4)
    line(im,1335,640,1530,590,INK,18)
    ellipse(im,1160,620,62,42,WHITE,INK,3); ellipse(im,1160,620,25,22,'#f6bd35','#d89523',2)
    box(im,870,510,1020,700,'#d9e0e5',INK,5); ellipse(im,945,510,75,25,'#f1f3f4',INK,4)
    text(im,'COOK THE BASICS',1180,220,.7,INK,2,True)

def icon_tidy(im,f):
    host(im,530,795,.85,'talk','open',f)
    # shelves / labeled boxes / key hook
    for y in (360,550,740): line(im,870,y,1550,y,'#866448',10)
    for i in range(6):
        x=920+(i%3)*220; y=410+(i//3)*190
        box(im,x,y,x+150,y+100,['#cfa66c','#9fc3d7','#b8cf93'][i%3],INK,4)
        text(im,['KEYS','GYM','WORK','BOOKS','CABLES','TEA'][i],x+75,y+65,.32,INK,1,True)
    ellipse(im,1450,360,24,24,'#f1cd52',INK,4); line(im,1450,383,1450,438,'#f1cd52',7); line(im,1450,420,1475,420,'#f1cd52',5)

def icon_calendar(im,f):
    host(im,560,790,.88,'talk','write',f)
    box(im,930,300,1500,810,WHITE,INK,6)
    box(im,930,300,1500,390,RED,INK,5)
    text(im,'THIS WEEK',1215,360,.62,WHITE,2,True)
    for i in range(1,4): line(im,930,390+i*105,1500,390+i*105,'#c9c9c9',3)
    for i in range(1,5): line(im,930+i*114,390,930+i*114,810,'#c9c9c9',3)
    for i,(tx,ty) in enumerate([(990,450),(1220,560),(1370,680)]): box(im,tx,ty,tx+90,ty+48,['#9fc3d7','#b8cf93','#f2b2a0'][i],INK,2)
    ellipse(im,1535,260,65,65,WHITE,INK,5); line(im,1535,260,1535,220,INK,4); line(im,1535,260,1570,275,INK,4)

def icon_money(im,f):
    host(im,560,790,.9,'think','think',f)
    # jar, coins, simple budget bars
    ellipse(im,1120,690,210,55,'#9fc3d7',INK,5); box(im,910,455,1330,690,'#cde6ee',INK,5,.7); ellipse(im,1120,455,210,55,'#e7f4f7',INK,5)
    for i in range(5): ellipse(im,1040+i*45,620-i*28,42,14,'#e4b93e','#9a7420',3)
    for i,h in enumerate([120,210,300]):
        box(im,1420,790-h,1480,790,['#d94a45','#e6a34d','#64b87a'][i],INK,3)
    text(im,'EARN 10 - SPEND 8',1210,220,.65,INK,2,True)

def icon_strength(im,f):
    host(im,590,790,.9,'calm','think',f)
    # mirror and climbing bars
    ellipse(im,1190,535,155,245,'#dceef2',INK,7); line(im,1190,780,1190,850,INK,8)
    for i in range(5): box(im,930+i*100,810-i*60,990+i*100,850,'#9fc3d7' if i<3 else '#d94a45',INK,3)
    bubble(im,1260,240,450,120,'KNOW YOUR LIMITS',700,690)

def icon_curiosity(im,f):
    host(im,590,790,.9,'talk','open',f)
    ellipse(im,1160,500,150,150,'#e6f2fa',INK,7); ellipse(im,1160,500,92,92,'#ffffff',INK,4); line(im,1250,590,1390,730,INK,16)
    # dotted winding path
    for i in range(12): ellipse(im,820+i*62,820-60*math.sin(i/11*math.pi),10,10,PURPLE,PURPLE,0)
    ellipse(im,1490,760,42,42,'#ffd65a',INK,4); text(im,'?',1490,780,.9,INK,2,True)

def icon_emotion(im,f):
    host(im,590,790,.9,'think','think',f)
    # emotion color wheel and masks
    cols=['#e64d4d','#f0b341','#69b96f','#579fd2','#8e6cc1','#ef7fa4']
    for i,c in enumerate(cols):
        a0=i*60; cv2.ellipse(im,(1160,500),(170,170),0,a0,a0+58,rgb(c),-1,cv2.LINE_AA)
    cv2.ellipse(im,(1160,500),(170,170),0,0,360,rgb(INK),5,cv2.LINE_AA)
    for i,c in enumerate(cols):
        a=math.radians(i*60+30); text(im,['ANGER','FEAR','CALM','SAD','SHAME','JOY'][i],1160+220*math.cos(a),500+220*math.sin(a),.32,INK,1,True)
    ellipse(im,1160,500,75,75,WHITE,INK,4); ellipse(im,1138,485,8,12,INK,INK,0); ellipse(im,1182,485,8,12,INK,INK,0); line(im,1138,535,1182,535,INK,4)

def icon_control(im,f):
    host(im,580,790,.88,'calm','open',f)
    # pressure gauge / kettle
    ellipse(im,1160,520,180,180,'#e9e9e9',INK,7)
    for i in range(7):
        a=math.radians(210+i*20); line(im,1160+130*math.cos(a),520+130*math.sin(a),1160+155*math.cos(a),520+155*math.sin(a),RED if i>4 else INK,4)
    ang=math.radians(250+40*math.sin(f*.06)); line(im,1160,520,1160+120*math.cos(ang),520+120*math.sin(ang),RED,7)
    ellipse(im,1370,760,130,75,'#697781',INK,5); line(im,1260,720,1200,680,INK,11); cv2.ellipse(im,(1370,690),(85,45),0,180,360,rgb(INK),5,cv2.LINE_AA)
    for i in range(3): ellipse(im,1370+i*20,610-i*35,8+4*i,14+5*i,'#cccccc','#cccccc',0,.45)

def icon_still(im,f):
    host(im,960,710,1.1,'calm','open',f)
    # crossed phone and quiet rings
    box(im,1330,500,1450,760,'#2e3239',INK,6); ellipse(im,1390,725,12,12,'#6f7780','#6f7780',0)
    line(im,1300,470,1480,790,RED,11); line(im,1480,470,1300,790,RED,11)
    text(im,'10 MINUTES OF QUIET',960,210,.75,INK,2,True)
    for r in (170,230,290): cv2.ellipse(im,(960,600),(r,int(r*.55)),0,200,340,rgb('#9fc3d7'),4,cv2.LINE_AA)

def icon_priority(im,f):
    host(im,560,790,.88,'talk','point',f)
    # reorderable blocks
    labels=['FAMILY','WORK','HEALTH','LEARN']
    ys=[700,580,460,340]
    for i,(lab,y) in enumerate(zip(labels,ys)):
        x=950+40*math.sin(f*.05+i)
        box(im,x,y,x+410,y+82,['#d94a45','#579fd2','#64b87a','#e6a34d'][i],INK,4)
        text(im,lab,x+205,y+55,.48,WHITE,1,True)
    for i in range(3): line(im,830,380+i*120,880,420+i*120,INK,5); line(im,880,420+i*120,830,460+i*120,INK,5)

def icon_mountain(im,f):
    host(im,570,790,.9,'smile','point',f)
    poly(im,[(760,850),(1110,350),(1450,850)],'#8d97a5',INK,5)
    poly(im,[(1040,440),(1110,350),(1185,445),(1135,420),(1090,455)],'#f4f4f4','#f4f4f4',0)
    line(im,1110,350,1110,240,INK,7); poly(im,[(1110,240),(1270,280),(1110,320)],RED,INK,4)
    text(im,'CHOOSE A WORTHY CLIMB',1130,190,.65,INK,2,True)

def icon_intro(im,f):
    host(im,960,710,1.25,'talk','open',f); companion(im,1320,780,.85,f)
    bubble(im,590,280,500,145,'TRUONG THANH?',850,610)
    text(im,'A PROCEDURAL MOTION COMIC',960,215,.45,'#777777',1,True)

def icon_outro(im,f):
    host(im,960,720,1.15,'smile','open',f); companion(im,1290,795,.8,f)
    text(im,'CHON DIEU XUNG DANG',960,185,1.05,INK,3,True)
    text(im,'script + picture + voice generated by code',960,245,.4,'#777777',1,True)

ICONS={
'intro':icon_intro,'accept':icon_crowd,'listen':icon_listen,'meet':icon_meet,'debate':icon_debate,'feedback':icon_feedback,'stage':icon_stage,'bridge':icon_bridge,'help':icon_help,'thanks':icon_thanks,'swim':icon_swim,'repair':icon_repair,'cook':icon_cook,'tidy':icon_tidy,'calendar':icon_calendar,'money':icon_money,'strength':icon_strength,'curiosity':icon_curiosity,'emotion':icon_emotion,'control':icon_control,'still':icon_still,'priority':icon_priority,'mountain':icon_mountain,'outro':icon_outro}

SKILLS=[
('intro',0,'22 KY NANG DE TRUONG THANH',''),
('accept',1,'CHAP NHAN KHONG AI CUNG THICH MINH','GIAO TIEP VA QUAN HE'),
('listen',2,'LANG NGHE CHU DONG','GIAO TIEP VA QUAN HE'),
('meet',3,'NOI CHUYEN VOI NGUOI MOI QUEN','GIAO TIEP VA QUAN HE'),
('debate',4,'TRANH LUAN VAN MINH','GIAO TIEP VA QUAN HE'),
('feedback',5,'GOP Y MANG TINH XAY DUNG','GIAO TIEP VA QUAN HE'),
('stage',6,'TRINH BAY TRUOC DAM DONG','GIAO TIEP VA QUAN HE'),
('bridge',7,'HOA GIAI SAU MAU THUAN','GIAO TIEP VA QUAN HE'),
('help',8,'NHO GIUP DO KHI CAN','GIAO TIEP VA QUAN HE'),
('thanks',9,'BIET ON VA NOI CAM ON','GIAO TIEP VA QUAN HE'),
('swim',10,'HOC BOI','TU CHAM SOC BAN THAN'),
('repair',11,'DON DEP VA SUA DO DON GIAN','TU CHAM SOC BAN THAN'),
('cook',12,'NAU AN CO BAN','TU CHAM SOC BAN THAN'),
('tidy',13,'SONG NGAN NAP','TU CHAM SOC BAN THAN'),
('calendar',14,'QUAN LY LICH CA NHAN','TIEN BAC - THOI GIAN - CONG VIEC'),
('money',15,'CHI TIEU IT HON SO TIEN KIEM DUOC','TIEN BAC - THOI GIAN - CONG VIEC'),
('strength',16,'CHAP NHAN MINH KHONG GIOI','LAM CHU BAN THAN'),
('curiosity',17,'THEO DUOI SU TO MO','LAM CHU BAN THAN'),
('emotion',18,'GOI TEN CAM XUC','LAM CHU BAN THAN'),
('control',19,'KIEM SOAT CAM XUC','LAM CHU BAN THAN'),
('still',20,'NGOI YEN TINH MUOI PHUT','LAM CHU BAN THAN'),
('priority',21,'SAP XEP THU TU UU TIEN','LAM CHU BAN THAN'),
('mountain',22,'CHON DIEU XUNG DANG DE NO LUC','LAM CHU BAN THAN'),
('outro',0,'TRUONG THANH LA MOT HANH TRINH','')]

def render_shot(sid,f):
    idx=int(sid[1:])-1; kind,num,title,group=SKILLS[idx]
    im=bg(30+idx,paper=kind in ('accept','bridge','thanks'))
    ICONS[kind](im,f)
    title_card(im,num,title,group)
    flash=.12 if f==0 else 0
    zoom=.00035 if kind not in ('intro','outro') else .0007
    return finish_flat(im,f,flash=flash,shake=.22,zoom=zoom)
