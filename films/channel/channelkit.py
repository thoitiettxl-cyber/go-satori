"""Procedural YouTube-channel motion-comic kit: host, companion, studio props and chapter scenes.
Everything is drawn in code at 1920x1080; no bitmap inputs."""
import math
import numpy as np, cv2
from db import W,H
from films.trump.trumpkit import poly, ellipse, line, text
from films.adulting.adultingkit import INK,PINK,PINK2,SKIN,YELLOW,PURPLE,BLUE,RED,GREEN,PAPER,WHITE,GREY,DARK
from films.adulting.adultingkit import bg,finish_flat,host,companion,bubble,title_card,caption_bar,person_simple,box,rrbox

MAGENTA='#e0287a'; CYAN='#2f6fd6'; PALE='#edf4fb'; MINT='#dff0df'; ORANGE='#e6a34d'


def clamp(x,a=0,b=1): return max(a,min(b,x))
def ease(x): x=clamp(x); return x*x*(3-2*x)
def pulse(f,lo=0,hi=1,sp=.08): return lo+(hi-lo)*(0.5+0.5*math.sin(f*sp))

def arrow(im,x0,y0,x1,y1,col=INK,lw=6):
    line(im,x0,y0,x1,y1,col,lw)
    a=math.atan2(y1-y0,x1-x0)
    for da in (2.55,-2.55): line(im,x1,y1,x1+24*math.cos(a+da),y1+24*math.sin(a+da),col,lw)

def tag(im,x,y,s,txt,col=YELLOW,scale=.42):
    w=max(92,int(len(txt)*22*scale/.42)+34)
    rrbox(im,x,y,x+w,y+54,col,INK,3)
    text(im,txt,x+w/2,y+38,scale,INK,1,True)
    return w

def play_button(im,x,y,s=1,col=RED):
    rrbox(im,x-70*s,y-48*s,x+70*s,y+48*s,col,INK,int(4*s))
    poly(im,[(x-18*s,y-25*s),(x-18*s,y+25*s),(x+32*s,y)],WHITE,WHITE,0)

def phone(im,x,y,w=300,h=520,tilt=0):
    rrbox(im,x-w/2,y-h/2,x+w/2,y+h/2,'#252b35',INK,7)
    rrbox(im,x-w/2+22,y-h/2+36,x+w/2-22,y+h/2-34,WHITE,INK,4)
    ellipse(im,x,y+h/2-18,8,8,'#68717d','#68717d',0)

def check(im,x,y,s=1,col=GREEN):
    line(im,x,y,x+18*s,y+18*s,col,int(6*s)); line(im,x+18*s,y+18*s,x+44*s,y-18*s,col,int(6*s))

def cross(im,x,y,r=30,col=MAGENTA,lw=8):
    line(im,x-r,y-r,x+r,y+r,col,lw); line(im,x+r,y-r,x-r,y+r,col,lw)

def progress_bar(im,x,y,w,h,frac,col=CYAN,label=''):
    rrbox(im,x,y,x+w,y+h,WHITE,INK,3)
    frac=clamp(frac)
    if frac>0.01: box(im,x+5,y+5,x+5+(w-10)*frac,y+h-5,col,col,0)
    if label: text(im,label,x+w/2,y+h-9,.35,INK,1,True)

def coin(im,x,y,r=24):
    ellipse(im,x,y,r,r,'#f4c34f','#9a7420',3)
    text(im,'$',x,y+10,.55,'#9a7420',1,True)

def draw_dots(im,n,f,y=900):
    for i in range(16):
        x=500+i*60
        fill=CYAN if i<n else WHITE
        ellipse(im,x,y,13,13,fill,INK,2)
        if i<n: text(im,str(i+1),x,y+7,.28,WHITE,1,True)

def opening_underline(im,f,title):
    p=ease(f/40)
    line(im,450,176,450+1020*p,176,MAGENTA,9)

def scene_y1(im,f):
    host(im,520,790,.94,'talk','open',f)
    companion(im,1425,790,.78,f)
    # giant phone with frozen zero view counter
    phone(im,1030,570,360,610)
    rrbox(im,890,355,1170,500,PALE,INK,4)
    play_button(im,1030,425,.8)
    text(im,'VIEWS',1030,575,.52,INK,1,True)
    text(im,'0',1030,665,1.55,MAGENTA,3,True)
    if 80<f<230: bubble(im,1365,300,180,115,'?',1325,720)
    # small subscriber graph: the flat start that the film then fixes
    rrbox(im,1215,545,1535,735,WHITE,INK,4)
    text(im,'SUBS',1280,585,.42,INK,1,True)
    line(im,1260,695,1495,695,INK,3); line(im,1260,610,1260,695,INK,3)
    pts=[]
    for k in range(8):
        xx=1275+k*28; yy=682-7*k-18*max(0,k-5)-2*math.sin(f*.1+k)
        pts.append((xx,yy))
        if k: line(im,*pts[-2],*pts[-1],CYAN,4)
    ellipse(im,pts[-1][0],pts[-1][1],7,7,CYAN,INK,2)
    # studio desk edge, microphone and camera light anchor the host in a creator studio
    box(im,275,820,740,870,'#8a6246',INK,4)
    line(im,340,820,340,760,INK,6); ellipse(im,340,742,22,30,'#333942',INK,4)
    rrbox(im,575,735,675,815,'#2e3239',INK,4); ellipse(im,625,775,24,24,CYAN,INK,3)
    # chapter roadmap fills across the chapter
    n=int(clamp((f-80)/340)*16)
    draw_dots(im,n,f,880)
    text(im,'16 CAU HOI',960,950,.55,INK,1,True)

def scene_y2(im,f):
    host(im,470,790,.9,'think','think',f)
    # background crowd fades into grey
    for i in range(10):
        x=790+(i%5)*145; y=620+(i//5)*145
        ellipse(im,x,y-38,23,29,'#bdbdb8','#bdbdb8',0,.55)
        ellipse(im,x,y+30,38,42,'#cfcfca','#cfcfca',0,.4)
    # one viewer sharpens and gains tags
    p=ease((f-45)/180)
    x,y=1235,650
    person_simple(im,x,y,1.18,YELLOW if p>.75 else GREY,f)
    text(im,'25',x-88,y-120+8*math.sin(f*.13),.55,INK,1,True)
    rrbox(im,x+72,y-156,x+210,y-104,WHITE,INK,3); text(im,'21:00',x+141,y-120,.43,CYAN,1,True)
    bubble(im,x+10,y-210,250,100,'LO NOI',x-20,y-105)
    # magnifier held by companion, slow scan
    mx=1060+40*math.sin(f*.045); my=530+20*math.cos(f*.06)
    ellipse(im,mx,my,92,92,WHITE,INK,7); ellipse(im,mx,my,64,64,'#ffffff',CYAN,3)
    line(im,mx+65,my+65,mx+145,my+145,INK,13)
    companion(im,1510,805,.72,f)
    text(im,'MOT NGUOI CU THE',1160,265,.68,INK,2,True)

def scene_y3(im,f):
    host(im,500,795,.88,'talk','write',f)
    companion(im,1505,795,.72,f)
    # long promise banner and typed lines
    rrbox(im,760,300,1490,465,WHITE,INK,6)
    labels=['LAM GI','CHO AI','NHAN GI']
    for i,lab in enumerate(labels):
        show=int(clamp((f-45-i*70)/35)*len(lab))
        text(im,lab[:show],1130,355+i*45,.55,INK,2,True)
    # wide funnel narrowing to point of view
    wide=['TECH','GAME','VLOG','HOWTO']
    for i,lab in enumerate(wide):
        xx=820+i*145+8*math.sin(f*.08+i)
        tag(im,xx,560,1,lab,GREY,.34)
    for x0 in (810,980,1150,1320): line(im,x0+40,625,1115,730,'#a9a9a4',4)
    poly(im,[(840,620),(1390,620),(1165,760),(1065,760)],PALE,CYAN,5,.75)
    arrow(im,1115,745,1115,840,MAGENTA,9)
    tag(im,930,850,1,'GOC NHIN RIENG',YELLOW,.5)
    # companion seal
    ellipse(im,1450,445,54,54,YELLOW,INK,4); text(im,'OK',1450,460,.45,INK,1,True)

def scene_y4(im,f):
    host(im,460,800,.85,'talk','point',f)
    companion(im,1530,805,.7,f)
    # left phone-sized thumbnail with thirds
    x0,y0,x1,y1=680,300,1160,780
    rrbox(im,x0,y0,x1,y1,WHITE,INK,6)
    for q in (1,2):
        line(im,x0+(x1-x0)*q/3,y0,x0+(x1-x0)*q/3,y1,CYAN,2)
        line(im,x0,y0+(y1-y0)*q/3,x1,y0+(y1-y0)*q/3,CYAN,2)
    face_x=x0+150+12*math.sin(f*.08)
    ellipse(im,face_x,y0+165,85,95,SKIN,INK,5)
    ellipse(im,face_x-32,y0+150,9,13,INK,INK,0); ellipse(im,face_x+32,y0+150,9,13,INK,INK,0)
    rrbox(im,x0+215,y0+260,x1-35,y0+345,YELLOW,INK,4)
    text(im,'3 WORDS',x0+345,y0+315,.55,INK,2,True)
    # right title strip keyword slides to front
    rrbox(im,1215,345,1710,455,WHITE,INK,5)
    slide=int(150*ease((f-90)/100))
    box(im,1235+slide,365,1385+slide,430,YELLOW,INK,2)
    text(im,'KEY',1305+slide,410,.48,INK,2,True)
    text(im,'TITLE REST',1535,410,.45,'#777777',1,True)
    # cluttered alternate crossed out
    rrbox(im,1240,545,1690,760,WHITE,INK,4)
    for i in range(9): ellipse(im,1300+(i%3)*115,600+(i//3)*48,36,22,[MAGENTA,CYAN,YELLOW][i%3],INK,2)
    text(im,'ALL CAPS!!!',1460,725,.45,INK,2,True)
    cross(im,1465,650,145,MAGENTA,10)
    tag(im,650,815,1,'PHAC TRUOC KHI QUAY',YELLOW,.42)

def scene_y5(im,f):
    host(im,760,805,.9,'talk','point',f)
    # stopwatch ring counting to 30
    cx,cy=1080,455
    ellipse(im,cx,cy,145,145,WHITE,INK,8)
    for i in range(12):
        a=i*math.pi/6; line(im,cx+123*math.cos(a),cy+123*math.sin(a),cx+137*math.cos(a),cy+137*math.sin(a),INK,3)
    val=min(30,int(f*30/479))
    a=-math.pi/2+val/30*2*math.pi
    line(im,cx,cy,cx+105*math.cos(a),cy+105*math.sin(a),CYAN,7)
    text(im,str(val),cx,cy+42,1.35,CYAN,3,True)
    text(im,'30 GIAY DAU',cx,665,.55,INK,2,True)
    # long intro ribbon pushed away
    off=120+460*ease((f-90)/160)
    rrbox(im,850+off,760,1670+off,830,GREY,INK,4)
    text(im,'HELLO + LOGO + SUBSCRIBE',1260+off,810,.43,INK,1,True)
    companion(im,1715,820,.68,f)
    # promise drops into first timeline slot
    drop=100*(1-ease((f-40)/90))
    rrbox(im,770,700-drop,1025,760-drop,YELLOW,INK,4)
    text(im,'LOI HUA',897,742-drop,.46,INK,1,True)
    for i in range(4): box(im,1050+i*140,710,1170+i*140,758,WHITE,INK,2)
    # intro gauge
    ellipse(im,1530,500,120,120,WHITE,INK,6)
    ga=math.radians(210+90*ease((f-150)/170)+8*math.sin(f*.09))
    line(im,1530,500,1530+88*math.cos(ga),500+88*math.sin(ga),MAGENTA,6)
    text(im,'INTRO %',1530,650,.42,INK,1,True)

def curve_y(x):
    t=(x-610)/900
    return 650-105*t+92*math.exp(-((t-.47)/.11)**2)-78*math.exp(-((t-.76)/.07)**2)

def scene_y6(im,f):
    # axes and animated retention curve
    line(im,600,720,1530,720,INK,5); line(im,600,300,600,720,INK,5)
    text(im,'100',550,330,.38,INK,1,True); text(im,'TIME',1420,765,.38,INK,1,True)
    p=ease((f-40)/250)
    lastx=610+900*p
    prev=(610,curve_y(610))
    for x in range(620,int(lastx),18):
        cur=(x,curve_y(x)); line(im,prev[0],prev[1],cur[0],cur[1],CYAN,6); prev=cur
    # magenta dip and yellow spike
    dipx=610+900*.47; dipy=curve_y(dipx)
    spikex=610+900*.76; spikey=curve_y(spikex)
    ellipse(im,dipx,dipy,18,18,MAGENTA,INK,3); tag(im,dipx-80,dipy+52,1,'DAI DONG',MAGENTA,.36)
    ellipse(im,spikex,spikey,18,18,YELLOW,INK,3); text(im,'?',spikex,spikey+13,.65,INK,2,True)
    # boat riding curve
    bx=610+900*(0.08+0.84*(0.5+0.5*math.sin(f*.035)))
    by=curve_y(bx)-28
    poly(im,[(bx-54,by),(bx+54,by),(bx+34,by+28),(bx-34,by+28)],'#b98b55',INK,4)
    host(im,bx,by-68,.43,'calm','open',f)
    # playhead scrub and magnifier
    px=610+900*(0.5+0.43*math.sin(f*.055))
    line(im,px,315,px,720,'#999999',3)
    ellipse(im,spikex+60,spikey-70,54,54,WHITE,INK,5); line(im,spikex+96,spikey-34,spikex+150,spikey+20,INK,9)
    companion(im,1625,815,.72,f)
    text(im,'DUNG DOAN - MO BIEU DO',1070,235,.62,INK,2,True)

def scene_y7(im,f):
    host(im,430,810,.82,'talk','write',f)
    companion(im,1645,815,.68,f)
    labels=['Y TUONG','DAN Y','QUAY','DUNG','THUMB','DANG']; times=['2H','1H','3H','4H','1H','15P']
    xstart=610; gap=190; y=430
    line(im,590,715,1690,715,INK,8)
    for x in range(620,1690,80): ellipse(im,x,715,14,14,'#555b63',INK,2)
    travel=(f*1.45)%1120
    tilex=610+travel
    rrbox(im,tilex,645,tilex+112,700,PALE,INK,3); play_button(im,tilex+56,672,.32)
    for i,(lab,tm) in enumerate(zip(labels,times)):
        x=xstart+i*gap
        rrbox(im,x,y,x+150,y+115,WHITE,INK,4)
        text(im,lab,x+75,y+52,.34,INK,1,True)
        tag(im,x+22,y+140,1,tm,CYAN,.32)
        if travel+56>x+75: check(im,x+30,y+73,.65)
    # waste flag at slowest station oscillates
    wx=xstart+3*gap+75
    line(im,wx,380,wx,300,INK,4)
    poly(im,[(wx,300),(wx+100,325),(wx,350)],MAGENTA,INK,3)
    text(im,'LANG PHI',wx+50,393,.31,MAGENTA,1,True)
    # clipboard
    rrbox(im,250,430,500,650,WHITE,INK,5)
    for i in range(4): line(im,285,490+i*38,460,490+i*38,'#9a9a94',3)
    text(im,'CHECKLIST',375,468,.35,INK,1,True)
    text(im,'QUY TRINH > CAM HUNG',1040,235,.65,INK,2,True)

def scene_y8(im,f):
    host(im,410,810,.84,'calm','point',f)
    companion(im,1605,815,.7,f)
    # frantic row burns out
    text(im,'3 VIDEO/TUAN',730,255,.42,MAGENTA,1,True)
    for week in range(8):
        for k in range(3):
            x=730+week*72+k*17; y=300
            active=week<4 and (f/8+week+k)%7>1
            ellipse(im,x,y,7,7,MAGENTA if active else '#777777',INK,1)
    for week in range(4,8):
        x=730+week*72+18
        line(im,x-12,285,x+24,315,'#888884',5)
    # steady row across 52 tiny cells
    text(im,'1 VIDEO/TUAN',730,420,.42,CYAN,1,True)
    for week in range(52):
        x=690+week*19; y=465
        box(im,x,y,x+14,y+28,WHITE,'#b8b8b2',1)
        if week<int(clamp((f-60)/300)*52): ellipse(im,x+7,y+14,5,5,CYAN,CYAN,0)
    # battery heart stays green
    bx,by=1270,635
    rrbox(im,bx-100,by-45,bx+100,by+45,WHITE,INK,4); box(im,bx+100,by-15,bx+118,by+15,INK,INK,0)
    fill=.72+.18*math.sin(f*.07)
    box(im,bx-92,by-35,bx-92+184*fill,by+35,GREEN,GREEN,0)
    text(im,'PIN',bx,by+12,.42,WHITE,1,True)
    tag(im,1320,730,1,'BAO TRUOC KHI DOI LICH',YELLOW,.36)
    text(im,'1 VIDEO/TUAN x 1 NAM',1100,205,.66,INK,2,True)

def scene_y9(im,f):
    host(im,430,805,.84,'calm','think',f)
    companion(im,1650,815,.7,f)
    # dashboard shell
    rrbox(im,650,270,1530,820,'#f7f7f2',INK,6)
    text(im,'STUDIO',770,325,.5,INK,2,True)
    # tiles
    rrbox(im,710,370,1010,550,WHITE,INK,4); text(im,'CTR',860,420,.55,INK,2,True)
    # sand timer
    poly(im,[(820,455),(900,455),(860,495)],PALE,INK,3); poly(im,[(820,535),(900,535),(860,495)],PALE,INK,3)
    tag(im,910,485,1,'24H',YELLOW,.4)
    rrbox(im,1050,370,1350,550,WHITE,INK,4); text(im,'RETENTION',1200,420,.43,INK,2,True)
    progress_bar(im,1095,470,210,34,.62+0.05*math.sin(f*.05),CYAN)
    tag(im,1135,510,1,'1-2 NGAY',GREY,.32)
    # inflated public views balloon deflates a little
    rrbox(im,710,590,1010,770,WHITE,INK,4); text(im,'VIEWS',860,635,.5,INK,2,True)
    r=52+18*(1-ease((f-120)/160))+4*math.sin(f*.09)
    ellipse(im,865,710,r,r*.78,'#e8b7cf',MAGENTA,4)
    tag(im,918,710,1,'CO-VIEW',GREY,.29)
    # trusted tiles highlighted blue
    rrbox(im,1050,590,1350,770,PALE,CYAN,5); text(im,'GIO XEM',1200,640,.5,CYAN,2,True)
    progress_bar(im,1100,690,205,36,.75+0.04*math.sin(f*.06),CYAN)
    arrow(im,1450,650,1370,660,CYAN,5)
    text(im,'GIO XEM > LUOT XEM',1100,225,.64,INK,2,True)

def scene_y10(im,f):
    host(im,410,810,.82,'talk','write',f)
    companion(im,1640,815,.7,f)
    xs=[760,1120,1480]; labs=['A','B','C']
    watch=[.52,.86,.67]; ctr=[.82,.44,.91]
    for i,x in enumerate(xs):
        # easel and thumbnail
        line(im,x-70,740,x-30,500,INK,7); line(im,x+70,740,x+30,500,INK,7); line(im,x,735,x,510,INK,5)
        rrbox(im,x-95,400,x+95,540,[PALE,MINT,'#f4e2ea'][i],INK,5)
        play_button(im,x,470,.55,[CYAN,GREEN,MAGENTA][i])
        text(im,labs[i],x,585,.75,INK,2,True)
        # ctr magenta small scale and watch blue large scale
        progress_bar(im,x-88,625,176,24,ctr[i]*(.75+.25*ease(f/180)),MAGENTA,'CTR')
        progress_bar(im,x-88,672,176,30,watch[i]*(.75+.25*ease(f/180)),CYAN,'GIO XEM')
    # trophy over B, the watch-time winner
    tx=1120; ty=330+10*math.sin(f*.08)
    ellipse(im,tx,ty,42,34,YELLOW,INK,4); box(im,tx-18,ty+28,tx+18,ty+62,YELLOW,INK,3)
    text(im,'THANG = GIO XEM',1120,250,.56,INK,2,True)
    # one-change dial and old-video tray
    ellipse(im,505,445,75,75,WHITE,INK,5)
    a=math.radians(225+55*math.sin(f*.07)); line(im,505,445,505+52*math.cos(a),445+52*math.sin(a),MAGENTA,5)
    text(im,'1 THAY DOI',505,555,.35,INK,1,True)
    rrbox(im,230,650,590,750,WHITE,INK,4); text(im,'THU VOI VIDEO CU',410,710,.36,INK,1,True)

def scene_y11(im,f):
    host(im,520,810,.88,'smile','open',f)
    companion(im,1560,820,.72,f)
    # source video tile and floating comments
    rrbox(im,820,640,1110,790,PALE,INK,5); play_button(im,965,715,.65)
    tag(im,820,805,1,'SUB 213',GREY,.34)
    qs=['LAM SAO BAT DAU?','DUNG MAY NAO?','BAO LAU DANG?']
    for i,q in enumerate(qs):
        ph=(f*.65+i*150)%430
        y=640-ph; x=1160+i*125+12*math.sin(f*.07+i)
        a=clamp((430-ph)/90)*clamp(ph/70)
        rrbox(im,x,y,x+315,y+62,WHITE,INK,3)
        text(im,q,x+157,y+40,.3,INK,1,True)
        if a>.5: bubble(im,x-70,y+88,125,55,'TRA LOI',x-10,y+55)
    # repeated question becomes idea card
    for j in range(3): rrbox(im,1255+j*13,255+j*10,1515+j*13,330+j*10,WHITE,INK,2)
    line(im,1290,290,1480,290,MAGENTA,3); line(im,1290,310,1440,310,MAGENTA,3)
    arrow(im,1385,355,1385,430,YELLOW,5)
    rrbox(im,1245,440,1535,535,YELLOW,INK,4); text(im,'VIDEO SAU',1390,500,.5,INK,2,True)
    text(im,'TRA LOI TUNG NGUOI',1080,215,.66,INK,2,True)

def scene_y12(im,f):
    companion(im,1570,820,.7,f)
    # cliffs and trust bridge
    poly(im,[(230,760),(720,760),(620,1080),(210,1080)],'#8d806c',INK,4)
    poly(im,[(1190,760),(1690,760),(1710,1080),(1290,1080)],'#8d806c',INK,4)
    labels=['TIEU DE DUNG','NOI RO TAI TRO','KHAI BAO AI']
    p=ease((f-45)/260)
    nplank=max(1,int(1+p*9))
    for i in range(nplank):
        x=695+i*55; y=735+20*math.sin(i/9*math.pi)
        box(im,x,y,x+45,y+30,'#b98b55',INK,3)
    for i,lab in enumerate(labels):
        x=765+i*155
        if nplank>i*3+2: text(im,lab,x,715,.25,INK,1,True)
    host(im,500,800,.78,'talk','point',f)
    # clone conveyor into no-revenue bin
    line(im,720,905,1510,905,INK,7)
    for i in range(7):
        x=720+((f*1.3+i*105)%790)
        rrbox(im,x,850,x+82,895,GREY,INK,2)
        text(im,'KHUON',x+41,882,.22,INK,1,True)
    rrbox(im,1515,830,1745,955,'#777770',INK,5)
    text(im,'KHONG CHIA',1630,880,.32,WHITE,1,True); text(im,'DOANH THU',1630,920,.32,WHITE,1,True)
    # imperfect authentic tile glows
    gx=1320+5*math.sin(f*.12); gy=545+7*math.cos(f*.1)
    rrbox(im,gx-100,gy-65,gx+100,gy+65,YELLOW,INK,5)
    line(im,gx-65,gy-20,gx+65,gy-25,INK,3); line(im,gx-65,gy+15,gx+50,gy+10,INK,3)
    text(im,'THAT',gx,gy+48,.43,INK,1,True)
    text(im,'SU THAT LA LOI THE',1040,220,.66,INK,2,True)

def scene_y13(im,f):
    host(im,455,810,.85,'talk','point',f)
    companion(im,1620,820,.7,f)
    # flipping date card
    flip=abs(math.sin(min(f,80)/80*math.pi/2))
    rrbox(im,760,245,1130,365,YELLOW,INK,5)
    text(im,'01/02/2027',945,335,.8,INK,2,True)
    # money jar
    ellipse(im,1130,745,210,52,'#9fc3d7',INK,5); box(im,920,500,1340,745,'#cde6ee',INK,5,.55); ellipse(im,1130,500,210,52,'#e7f4f7',INK,5)
    for i in range(5): coin(im,1020+i*52,690-i*25,24)
    text(im,'MOC KIEM TIEN',1130,455,.48,INK,2,True)
    # progress bars
    progress_bar(im,760,560,430,48,.64+0.03*math.sin(f*.05),CYAN,'1000 SUB')
    progress_bar(im,760,635,430,48,.51+0.03*math.cos(f*.04),GREEN,'8000 GIO / 365 NGAY')
    rrbox(im,760,715,1190,775,PALE,INK,3); text(im,'20M SHORTS / 90 NGAY',975,757,.38,CYAN,1,True)
    # earlier milestone ladder
    for i in range(4): box(im,1380+i*62,790-i*55,1435+i*62,835-i*55,WHITE,INK,3)
    poly(im,[(1530,570),(1665,600),(1530,630)],MAGENTA,INK,3); line(im,1530,570,1530,690,INK,4)
    text(im,'500 SUB: HOI VIEN',1560,555,.32,INK,1,True)
    # calm coins counted by companion
    for i in range(4): coin(im,1450+i*38,770+4*math.sin(f*.12+i),18)
    text(im,'NGUON: YOUTUBE HELP',985,850,.34,'#777777',1,True)

def scene_y14(im,f):
    # quiet breathing scene, grey cloud slowly thinning
    cx,cy=900,710
    host(im,cx,cy,.92,'calm','open',f)
    # crossed-leg hint
    line(im,cx-65,cy+92,cx+65,cy+92,INK,12); line(im,cx+65,cy+92,cx-45,cy+122,INK,10); line(im,cx-65,cy+92,cx+45,cy+122,INK,10)
    # breathing circle expands/contracts
    r=110+35*math.sin(f*.045)
    cv2.ellipse(im,(int(cx),int(cy-80)),(int(r),int(r)),0,0,360,(191,226,246),5,cv2.LINE_AA)
    # cloud and stats phone, fading
    fade=1-.55*ease((f-170)/220)
    for dx,dy,rr in [(1110,350,72),(1180,345,88),(1255,365,66),(1165,405,95)]:
        ellipse(im,dx,dy,rr,rr*.62,'#aaaaaa','#888888',3,alpha=fade)
    for i in range(5): line(im,1100+i*42,455,1090+i*42,505,'#888888',3)
    rrbox(im,1295,365,1455,585,'#2e3239',INK,5)
    for i,h in enumerate([35,70,48,88]): box(im,1330+i*28,545-h,1348+i*28,545,CYAN,INK,1)
    cross(im,1375,475,72,MAGENTA,8)
    # supports appear around host
    rrbox(im,420,470,620,640,WHITE,INK,4); text(im,'DU PHONG',520,505,.36,INK,1,True)
    rrbox(im,450,535,510,595,PALE,INK,2); rrbox(im,525,535,585,595,PALE,INK,2)
    rrbox(im,380,685,565,775,WHITE,INK,4); text(im,'NGHI',472,742,.52,GREEN,2,True)
    line(im,1220,715,1600,715,INK,5)
    box(im,1245,660,1325,715,GREY,INK,3); text(im,'TRUOC',1285,650,.25,INK,1,True)
    box(im,1390,625,1470,715,YELLOW,INK,3); text(im,'NAY',1430,615,.25,INK,1,True)
    companion(im,1570,820,.72,f)
    text(im,'SO VOI CHINH MINH',1000,225,.66,INK,2,True)

def scene_y15(im,f):
    # mountain and switchback path
    poly(im,[(470,880),(960,250),(1500,880)],'#8d97a5',INK,5)
    poly(im,[(890,345),(960,250),(1045,350),(990,325),(940,355)],'#f4f4f4','#f4f4f4',0)
    pts=[(650,800),(1120,690),(735,565),(1190,450),(960,285)]
    for i in range(len(pts)-1): line(im,*pts[i],*pts[i+1],WHITE,18)
    for i in range(len(pts)-1): line(im,*pts[i],*pts[i+1],CYAN,5)
    labels=['T1: GIOI THIEU + NGUOI XEM','T2: 10 TIEU DE -> 3','T3: VIDEO 1 + DO THOI GIAN','T4: SUA 1 DIEM -> VIDEO 2']
    stage=min(3,int(clamp((f-60)/330)*4))
    for i in range(4):
        x,y=pts[i]
        col=YELLOW if i<=stage else WHITE
        rrbox(im,x-155,y-62,x+155,y-12,col,INK,3)
        text(im,labels[i],x,y-28,.24,INK,1,True)
    # climber position along segments
    t=clamp((f-70)/330)*3.999; seg=int(t); u=t-seg
    x0,y0=pts[seg]; x1,y1=pts[seg+1]
    hx=x0+(x1-x0)*u; hy=y0+(y1-y0)*u
    host(im,hx,hy-25,.42,'smile','point',f)
    # flag
    line(im,960,250,960,145,INK,6); poly(im,[(960,145),(1125,180),(960,218)],RED,INK,4)
    text(im,'30 NGAY',1040,180,.35,WHITE,1,True)
    companion(im,1510,820,.68,f)
    # checklist ticks
    rrbox(im,1435,500,1740,760,WHITE,INK,4); text(im,'CHECKLIST',1588,535,.34,INK,1,True)
    for i in range(4):
        y=575+i*43; box(im,1470,y,1498,y+28,WHITE,INK,2)
        if i<=stage: check(im,1473,y+4,.45)
        line(im,1520,y+15,1700,y+15,'#a5a59f',2)
    text(im,'BAT DAU NGAY',1040,910,.7,INK,2,True)

def scene_y16(im,f):
    # staircase chain of improving videos
    for i in range(6):
        x=390+i*190; y=805-i*72; w=125+i*9; h=78+i*5
        rrbox(im,x,y-h,x+w,y,WHITE if i<5 else YELLOW,INK,4)
        play_button(im,x+w/2,y-h/2,.38+i*.025,CYAN if i<5 else RED)
        if i: arrow(im,x-58,y-h+30,x-12,y-h+12,CYAN,3)
    # recap icons pop in sequence
    labels=['NGUOI XEM','LOI HUA','GIO XEM','PIN']
    for i,lab in enumerate(labels):
        p=ease((f-100-i*55)/45); s=.55+.45*p
        x=610+i*235; y=255+8*math.sin(f*.07+i)
        ellipse(im,x,y,67*s,67*s,[PALE,YELLOW,PALE,MINT][i],INK,4)
        if i==0:
            ellipse(im,x,y-8,13*s,17*s,SKIN,INK,2)
            poly(im,[(x-20*s,y+34*s),(x-15*s,y+2*s),(x+15*s,y+2*s),(x+20*s,y+34*s)],CYAN,INK,2)
        elif i==1: text(im,'OK',x,y+13,.5*s,INK,2,True)
        elif i==2:
            ellipse(im,x,y,29*s,29*s,WHITE,CYAN,3); line(im,x,y,x,y-20*s,CYAN,3); line(im,x,y,x+15*s,y,CYAN,3)
        else:
            rrbox(im,x-35*s,y-16*s,x+35*s,y+16*s,WHITE,INK,2); box(im,x-30*s,y-10*s,x+5*s,y+10*s,GREEN,GREEN,0)
        text(im,lab,x,y+95*s,.3,INK,1,True)
    host(im,625,820,.82,'smile','open',f)
    companion(im,1485,825,.75,f)
    # end card
    rrbox(im,760,500,1390,650,'#111111','#111111',4)
    text(im,'CAM ON',1075,575,.95,'#fff4d7',3,True)
    text(im,'MADE WITH CODE - GO-SATORI STYLE',1075,625,.31,'#fff4d7',1,True)
    # settling paper flecks
    for i in range(18):
        x=250+i*83; y=870+10*math.sin(f*.05+i)
        ellipse(im,x,y,3,3,'#c9c4b8','#c9c4b8',0,.55)

SCENES={
'intro':scene_y1,'listen':scene_y2,'priority':scene_y3,'curiosity':scene_y4,
'stage':scene_y5,'swim':scene_y6,'cook':scene_y7,'calendar':scene_y8,
'feedback':scene_y9,'repair':scene_y10,'meet':scene_y11,'bridge':scene_y12,
'money':scene_y13,'still':scene_y14,'mountain':scene_y15,'outro':scene_y16}

SKILLS=[
('intro',1,'XAY KENH YOUTUBE','16 CAU HOI'),
('listen',2,'NGUOI XEM LA AI','MOT NGUOI CU THE'),
('priority',3,'LOI HUA CUA KENH','MOT CAU GIOI THIEU'),
('curiosity',4,'TIEU DE + THUMBNAIL','NGAN - DUNG - RO'),
('stage',5,'30 GIAY DAU','VAO THANG VAN DE'),
('swim',6,'GIU CHAN NGUOI XEM','DUNG DOAN - MO BIEU DO'),
('cook',7,'QUY TRINH SAN XUAT','QUY TRINH > CAM HUNG'),
('calendar',8,'LICH DANG BEN VUNG','1 VIDEO/TUAN x 1 NAM'),
('feedback',9,'DOC SO DUNG CACH','GIO XEM > LUOT XEM'),
('repair',10,'THU VA SUA','TOI DA 3 - THANG = GIO XEM'),
('meet',11,'CONG DONG','TRA LOI TUNG NGUOI'),
('bridge',12,'NIEM TIN VA TINH THAT','SU THAT LA LOI THE'),
('money',13,'KIEM TIEN 2027','MOC MOI - NAM TRUOC'),
('still',14,'CHONG KIET SUC','SO VOI CHINH MINH'),
('mountain',15,'KE HOACH 30 NGAY','BAT DAU NGAY'),
('outro',16,'BAT DAU HOM NAY','CAM ON')]


def render_shot(sid,f):
    idx=int(sid[1:])-1; kind,num,title,cap=SKILLS[idx]
    im=bg(230+idx,paper=kind in ('bridge','still','outro'))
    SCENES[kind](im,f)
    title_card(im,num,title,'XAY KENH YOUTUBE')
    opening_underline(im,f,title)
    caption_bar(im,cap)
    flash=.10 if f==0 else 0
    zoom=.0035 if kind not in ('intro','outro') else .004
    return finish_flat(im,f,flash=flash,shake=1.55,zoom=zoom)
