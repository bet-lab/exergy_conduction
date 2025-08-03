import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import matplotlib.colors as mcolors
from matplotlib.font_manager import FontProperties as FP
from tailwind_colors import tw_colors
import os
import dartwork_mpl as dm

dm.use_dmpl_style()

### Function

## unit change
def D2K(Degree): #Degree to Kelvin
    Kelvin = Degree + 273.15
    return Kelvin
def K2D(Kelvin): #Kelvin to Degree
    Degree = Kelvin - 273.15
    return Degree
def arr2df_list(arr): # Array to DataFrame
    df_list = pd.DataFrame(arr)
    return df_list
def cm2in(cm): # cm to inch
    inch = cm/2.54
    return inch



### Constant

## Unit change 
d2h = 24
h2m = 60
h2s = 3600
s2h = 1/3600
m2s = 60  
s2m = 1/60
m2cm = 100

## plot control


# font, line size
fs = 8
FS = np.arange(fs, fs+4, 0.5)
LW = np.arange(0, 3.0, 0.25)


## Time variable
dt = 10 #[s] 
PST = 120 #PS:Pre Simulation[h]
TST = 144 #TS:Total Simulation[h]
MST = TST - PST #MS:Main Simulation[h]

ts_PST = int(PST*h2s/dt) # Number of pre-simulation time steps
ts_TST = int(TST*h2s/dt)+1 # Number of total simulation time steps

tN = int(TST*h2s/dt+1) # Number of time steps 
ts_s = np.array([dt*i for i in range(tN)]) # time step list [t1,t2,..., tN]
ts_m = ts_s*s2m; #minute
ts_h = ts_s*s2h; #hour


## Data uploading
file_path = "../output"
thin_int  = int(h2s/dt) # 1 hour thinned interval

FU_CI_T = pd.read_excel(f"{file_path}/FU_W1.xlsx", sheet_name='T')[::thin_int].iloc[:,1:-1]
FU_IC_T = pd.read_excel(f"{file_path}/FU_W4.xlsx", sheet_name='T')[::thin_int].iloc[:,1:-1] 
FU_CI_q = pd.read_excel(f"{file_path}/FU_W1.xlsx", sheet_name='q_node')[::thin_int]
FU_IC_q = pd.read_excel(f"{file_path}/FU_W4.xlsx", sheet_name='q_node')[::thin_int] 

PU_CI_T = pd.read_excel(f"{file_path}/PU_W1.xlsx", sheet_name='T')[::thin_int].iloc[:,1:-1]
PU_IC_T = pd.read_excel(f"{file_path}/PU_W4.xlsx", sheet_name='T')[::thin_int].iloc[:,1:-1]
PU_CI_q = pd.read_excel(f"{file_path}/PU_W1.xlsx", sheet_name='q_node')[::thin_int]
PU_IC_q = pd.read_excel(f"{file_path}/PU_W4.xlsx", sheet_name='q_node')[::thin_int]


# Data frame list
temp = [PU_CI_T, PU_IC_T, FU_CI_T, FU_IC_T]
heatflux = [PU_CI_q, PU_IC_q, FU_CI_q, FU_IC_q]

# meshgrid 써서 x_pos y_pos 좌표계 작성 
system_length = heatflux[0].shape[1]
time_hour_int = np.arange(PST,TST+1,1)
tint = time_hour_int[1]-time_hour_int[0]

x = np.arange(0.5,system_length,1)   # x coordinate nodes
y = time_hour_int
x_pos1, y_pos1 = np.meshgrid(x, y)
x_pos2, y_pos2 = np.meshgrid(x, y)  
x_pos3, y_pos3 = np.meshgrid(x, y) 
x_pos4, y_pos4 = np.meshgrid(x, y) 

x_pos = [x_pos1,x_pos2,x_pos3,x_pos4]
y_pos = [y_pos1,y_pos2,y_pos3,y_pos4]

# normalize constant
# 왼쪽엑서지 플로우는 heatflux 부호가 -, 오른쪽 플로는 heatflux부호가 +, 플럭스 크기에 따라서 적절히 노말라이즈 해줘야함. 
norm_const1 = heatflux[0].abs().max().max()    # normalize용 최대값 
norm_const2 = heatflux[1].abs().max().max()    # normalize용 최대값
norm_const3 = heatflux[2].abs().max().max()    # normalize용 최대값 
norm_const4 = heatflux[3].abs().max().max()    # normalize용 최대값 
norm_ratio = norm_const1/norm_const3    # 비교하는 케이스 사이의 max 비율

quiv_leg_decimal = 1
quiv_leg = 10**quiv_leg_decimal
norm_const1_ceil = int(np.ceil(norm_const1*quiv_leg))/quiv_leg   #cmap 레젠드 위해서 올림
norm_const2_ceil = int(np.ceil(norm_const2*quiv_leg))/quiv_leg   #cmap 레젠드 위해서 올림
norm_const3_ceil = int(np.ceil(norm_const3*quiv_leg))/quiv_leg   #cmap 레젠드 위해서 올림
norm_const4_ceil = int(np.ceil(norm_const4*quiv_leg))/quiv_leg   #cmap 레젠드 위해서 올림
norm_max = max([norm_const1_ceil,norm_const2_ceil,norm_const3_ceil,norm_const4_ceil])
norm_const_ceil = [norm_const1_ceil,norm_const2_ceil,norm_const3_ceil,norm_const4_ceil]


# u,v direction --------------------------------------------------- 
u1 = heatflux[0]
u2 = heatflux[1]
u3 = heatflux[2]
u4 = heatflux[3]

v1 = np.zeros(y_pos1.shape) # slicing을 통해 벡터 일정 간격으로 생성
v2 = np.zeros(y_pos2.shape) # slicing을 통해 벡터 일정 간격으로 생성
v3 = np.zeros(y_pos3.shape) # slicing을 통해 벡터 일정 간격으로 생성
v4 = np.zeros(y_pos4.shape) # slicing을 통해 벡터 일정 간격으로 생성

u = [u1,u2,u3,u4]
v = [v1,v2,v3,v4]


# quiver params ---------------------------------------------------
head_wd = 2.3
vx_pos = 0.43
vec_len = 1.0 # reverse relationship with the length of the arrow
shaft_wd = 0.17 

sc1 = norm_const1*vec_len # scale은 화살 길이에 대한 척도로 작을 수록 길어짐: 서브플랏으로 두케이스 비교할 경우에는 통일해야함
sc2 = norm_const2*vec_len # scale은 화살 길이에 대한 척도로 작을 수록 길어짐: 서브플랏으로 두케이스 비교할 경우에는 통일해야함
sc3 = norm_const3*vec_len # scale은 화살 길이에 대한 척도로 작을 수록 길어짐: 서브플랏으로 두케이스 비교할 경우에는 통일해야함
sc4 = norm_const4*vec_len # scale은 화살 길이에 대한 척도로 작을 수록 길어짐: 서브플랏으로 두케이스 비교할 경우에는 통일해야함
sc = [sc1,sc2,sc3,sc4]

# colormap ---------------------------------------------------
print(f"maximum heatflux: {norm_max} " + '[W/m2]')
heat_norm = mcolors.Normalize(vmin = 0, vmax = 60)
temp_norm = mcolors.Normalize(vmin = 10, vmax = 30)
tf_cmap = sns.light_palette('#333333', as_cmap=True)


# plot ===================================================
nrow = 2
ncol = 2
nfigs = nrow*ncol

# subplot  
fig, ax = plt.subplots(nrow, ncol, 
                       sharex=True, sharey=True, figsize=(cm2in(21.5),cm2in(14*2)), 
                       facecolor='none', edgecolor='k', squeeze=False, dpi =300)

# tick variables
xmin = [-0.25]*nfigs
xmax = [system_length+0.25]*nfigs
xint = [5]*nfigs
xmar = [0.25]*nfigs

ymin = [PST]*nfigs
ymax = [TST]*nfigs 
yint = [6]*nfigs
ymar = [tint*0.95]*nfigs


for ridx in range(nrow):
     for cidx in range(ncol):
        idx = ncol*ridx + cidx
        
        # temperature field ---------------------------------------------------
        tf = ax[ridx,cidx].imshow(temp[idx], 
                            aspect='auto', extent=[0,system_length,TST+tint/2,PST-tint/2], 
            cmap=tf_cmap, norm=temp_norm, alpha=1.0,)          
        
        # quiver plot ---------------------------------------------------
        q = ax[ridx,cidx].quiver(x_pos[idx], y_pos[idx] ,u[idx], v[idx], abs(u[idx]), cmap='dm.YlOrRd', norm=heat_norm,
        units ='xy', scale=sc[idx], width=shaft_wd, headwidth=head_wd) 
        ax[ridx,cidx].invert_yaxis() # invert y axis 

        # quiver key
        ax[ridx,cidx].quiverkey(q, X=vx_pos, Y=1.023, U=-norm_const_ceil[idx], 
            label=f': {norm_const_ceil[idx]} W/m$^2$', labelpos='E', labelsep=0.2,
            fontproperties = FP(size=FS[2]))  
        ax[ridx,cidx].quiverkey(q, X=vx_pos+0.35, Y=1.023, U=-norm_const_ceil[idx]/2, 
            label=f': {int(norm_const_ceil[idx]/2)} W/m$^2$', labelpos='E', labelsep=0.14,
            fontproperties = FP(size=FS[2]))        
        

        # label
        ax[1,cidx].set_xlabel('x coordinate [cm]', fontsize = FS[4])
        ax[ridx,0].set_ylabel('Elapsed time [h]',  fontsize = FS[4])


        # tick params
        ax[ridx,cidx].tick_params(direction='in', labelsize=FS[4], which='major', length=3, width=0.5)
        ax[ridx,cidx].tick_params(direction='in', labelsize=FS[4], which='minor', length=1.5,width=0.25)
        
        # xlim ylim 
        ax[ridx,cidx].set_xlim(xmin[idx]-xmar[idx], xmax[idx]+xmar[idx])
        ax[ridx,cidx].set_ylim(ymax[idx]+ymar[idx], ymin[idx]-ymar[idx])     
        
        # tick setting
        # number of major ticks
        # ax[ridx,cidx].xaxis.set_major_locator(ticker.MaxNLocator(6))
        # ax[ridx,cidx].yaxis.set_major_locator(ticker.MaxNLocator(5))
        
        # ax[ridx,cidx].set_xticks(np.arange(xmin[idx], xmax[idx]+xint[idx], xint[idx])) 
        ax[ridx,cidx].set_xticks(np.arange(0, system_length+5, 5).tolist()) 
        ax[ridx,cidx].set_yticks(np.arange(ymin[idx], ymax[idx]+yint[idx], yint[idx])) 
        
        # number of minor ticks
        ax[ridx,cidx].xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
        ax[ridx,cidx].yaxis.set_minor_locator(ticker.AutoMinorLocator(3))

        # grid 
        ax[ridx,cidx].grid(False)
        # annotation
        subplot_no = list(map(chr,range(97,123)))
        case_name = ['PU-CI', 'PU-IC', 'FU-CI', 'FU-IC']
        subplot_idx = '('+subplot_no[idx]+') ' + case_name[idx] #(a) + Internal
        ax[ridx,cidx].annotate(subplot_idx, xy=(.01, 1.04), xycoords='axes fraction',
            horizontalalignment='left', verticalalignment='top', fontsize=FS[3]) 
                
        # spine line width  
        for k in ['top','bottom','left','right']:
                ax[ridx,cidx].spines[k].set_visible(True)
                ax[ridx,cidx].spines[k].set_linewidth(0.5)
                ax[ridx,cidx].spines[k].set_color('k')         

plt.subplots_adjust(wspace=0.18,hspace=0.12, 
                    left=0.07,
                    right=0.93,
                    bottom=0.18,
                    top=0.975)


# colorbar 1 ---------------------------------------------------
cbar_width =  0.015 #vertical  
cbar_height = 0.010 #horizontal  
cbar_dist_v = 0.06; # vertical colorbar distance from bbox edge
cbar_dist_h = 0.03; # horizontal colorbar distance from bbox edge

# horizontal colorbars 
# colorbar1 temperature 
bbox1 = ax[1,0].get_position() # get the normalized axis original position 
bbox3 = ax[1,1].get_position() # get the normalized axis original position 
cb_ax1 = fig.add_axes([bbox1.x0, bbox1.y0-cbar_dist_v, bbox3.x1-bbox1.x0, cbar_height]) #[x_origin, y_origin, width, height]
cbar1  = fig.colorbar(tf, cax=cb_ax1, ax=ax[0,0], orientation='horizontal')
cbar1.ax.tick_params(which = "major" ,direction='in',labelsize=FS[3], length = 3, width = 0.5)
cbar1.ax.minorticks_off()
cbar1.ax.set_xlabel('Node temperature [$^{\circ}$C]', rotation=0, fontsize=FS[4], labelpad=5)
cbar1.locator = ticker.MultipleLocator(2)
cbar1.update_ticks()
cbar1.outline.set_linewidth(0.5)

# colorbar 2 ---------------------------------------------------
cbar_width =  0.015 # vertical  
cbar_height = 0.010 # horizontal  
cbar_dist_v = 0.13; # vertical colorbar distance from bbox edge
cbar_dist_h = 0.03; # horizontal colorbar distance from bbox edge

# vertical colorbars 
# colorbar2 heatflux  
bbox1 = ax[1,0].get_position() # get the normalized axis original position 
bbox3 = ax[1,1].get_position() # get the normalized axis original position 
cb_ax2 = fig.add_axes([bbox1.x0, bbox1.y0-cbar_dist_v, bbox3.x1-bbox1.x0, cbar_height]) #[x_origin, y_origin, width, height]
cbar2  = fig.colorbar(q, cax=cb_ax2, ax=ax[0,0], orientation='horizontal') 
cbar2.ax.tick_params(which = "major" ,direction='in',labelsize=FS[3], length = 3, width = 0.5)
cbar2.ax.minorticks_off()
cbar2.locator = ticker.MultipleLocator(10)
cbar2.ax.set_xlabel('Heat flux [W/m$^2$]', fontsize=FS[4], labelpad=5)
cbar2.update_ticks()
cbar2.outline.set_linewidth(0.5)

# save figure ---------------------------------------------------
file_path = '../figure'
file_name = os.path.basename(__file__)
figname = file_name
plt.savefig(file_path + '/' + figname +'.svg', dpi=600)
plt.savefig(file_path + '/' + figname +'.png', dpi=600)
plt.close()