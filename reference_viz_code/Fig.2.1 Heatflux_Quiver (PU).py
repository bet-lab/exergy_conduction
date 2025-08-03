import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import matplotlib.colors as mcolors
import proplot as pplt
from matplotlib.font_manager import FontProperties as FP
import math
import os
import warnings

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

# annotation
subplot_no = list(map(chr,range(97,123)))
case_name = ['W1', 'W2', 'W3',"W4"]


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

PU_W1_T = pd.read_excel(f"{file_path}/PU_W1.xlsx", sheet_name='T')[::thin_int]
PU_W2_T = pd.read_excel(f"{file_path}/PU_W2.xlsx", sheet_name='T')[::thin_int]
PU_W3_T = pd.read_excel(f"{file_path}/PU_W3.xlsx", sheet_name='T')[::thin_int]
PU_W4_T = pd.read_excel(f"{file_path}/PU_W4.xlsx", sheet_name='T')[::thin_int] 


PU_W1_q = pd.read_excel(f"{file_path}/PU_W1.xlsx", sheet_name='q_node')[::thin_int]
PU_W2_q = pd.read_excel(f"{file_path}/PU_W2.xlsx", sheet_name='q_node')[::thin_int]
PU_W3_q = pd.read_excel(f"{file_path}/PU_W3.xlsx", sheet_name='q_node')[::thin_int]
PU_W4_q = pd.read_excel(f"{file_path}/PU_W4.xlsx", sheet_name='q_node')[::thin_int] 


# Data frame list
temp = [PU_W1_T.iloc[:,1:-1], PU_W4_T.iloc[:,1:-1]] # remove the BC nodes temperature
heatflux = [PU_W1_q, PU_W4_q]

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
norm_const1 = heatflux[0].abs().max().max()    # normalize용 최대값 
norm_const4 = heatflux[1].abs().max().max()    # normalize용 최대값 
norm_const1_ceil = int(np.ceil(norm_const1*10))/10   #cmap 레젠드 위해서 올림
norm_const4_ceil = int(np.ceil(norm_const4*10))/10   #cmap 레젠드 위해서 올림
norm_max = max([norm_const1_ceil,norm_const4_ceil])
norm_const_ceil = [norm_const1_ceil,norm_const4_ceil]

# u,v direction --------------------------------------------------- 
u1 = heatflux[0]
u4 = heatflux[1]

v1 = np.zeros(y_pos1.shape) # slicing을 통해 벡터 일정 간격으로 생성
v4 = np.zeros(y_pos4.shape) # slicing을 통해 벡터 일정 간격으로 생성

u = [u1,u4]
v = [v1,v4]

# quiver params ---------------------------------------------------
heaPU_wd = 2.3
vx_pos = 0.43
vec_len = 1.22 # reverse relationship with the length of the arrow
shaft_wd = 0.19 

sc1 = norm_const1*vec_len # scale은 화살 길이에 대한 척도로 작을 수록 길어짐: 서브플랏으로 두케이스 비교할 경우에는 통일해야함
sc4 = norm_const4*vec_len # scale은 화살 길이에 대한 척도로 작을 수록 길어짐: 서브플랏으로 두케이스 비교할 경우에는 통일해야함
sc = [sc1,sc4]

# colormap ---------------------------------------------------
print(f"maximum heatflux: {norm_max} " + '[W/m2]')
heat_norm = mcolors.Normalize(vmin = 0, vmax = 60)
temp_norm = mcolors.Normalize(vmin = 10, vmax = 30)
tf_cmap = sns.light_palette('#333333', as_cmap=True)


# plot ====================================================================================================
nrow = 1
ncol = 2
nfigs = nrow*ncol

# subplot  
fig, ax = plt.subplots(nrow, ncol, 
                       sharex=True, sharey=True, figsize=(cm2in(21.5),cm2in(19.5)), 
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
        q = ax[ridx,cidx].quiver(x_pos[idx], y_pos[idx] ,u[idx], v[idx], abs(u[idx]), cmap='YlOrRd', norm=heat_norm,
        units ='xy', scale=sc[idx], width=shaft_wd, headwidth=heaPU_wd) 
        ax[ridx,cidx].invert_yaxis() # invert y axis 

        # quiver key
        ax[ridx,cidx].quiverkey(q, X=vx_pos, Y=1.02, U=-norm_const_ceil[idx], 
            label=f': {norm_const_ceil[idx]} W/m$^2$', labelpos='E', labelsep=0.23,
            fontproperties = FP(size=FS[2]))  
        ax[ridx,cidx].quiverkey(q, X=vx_pos+0.35, Y=1.02, U=-norm_const_ceil[idx]/2,
            label=f': {int(norm_const_ceil[idx]/2)} W/m$^2$', labelpos='E', labelsep=0.14,
            fontproperties = FP(size=FS[2]))        
        

        # label
        ax[0,cidx].set_xlabel('x coordinate [cm]', fontsize = FS[4])
        ax[ridx,0].set_ylabel('Elapsed time [h]',  fontsize = FS[4])

        # annotation
        subplot_idx =  ['(a) CI', '(b) IC']
        ax[ridx,cidx].annotate(subplot_idx[idx], xy=(.01, 1.01), xycoords='axes fraction',
            horizontalalignment='left', verticalalignment='bottom', fontsize=FS[2])  
        
        # figure settings 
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
                
        # spine line width  
        for k in ['top','bottom','left','right']:
                ax[ridx,cidx].spines[k].set_visible(True)
                ax[ridx,cidx].spines[k].set_linewidth(0.5)
                ax[ridx,cidx].spines[k].set_color('k')         

plt.subplots_adjust(wspace=0.18,hspace=0.12, 
                    left=0.07,
                    right=0.95,
                    bottom=0.23,
                    top=0.945)
# fig.tight_layout(h_pad=5, w_pad=5)


# colorbar 1 ---------------------------------------------------
cbar_height = 0.016 #horizontal 
cbar_dist_v = 0.08; # vertical colorbar distance from bbox edge

# horizontal colorbars 
# colorbar1 temperature 
bbox1 = ax[0,0].get_position() # get the normalized axis original position 
bbox3 = ax[0,1].get_position() # get the normalized axis original position 
cb_ax1 = fig.add_axes([bbox1.x0, bbox1.y0-cbar_dist_v, bbox3.x1-bbox1.x0, cbar_height]) #[x_origin, y_origin, width, height]
cbar1  = fig.colorbar(tf, cax=cb_ax1, ax=ax[0,0], orientation='horizontal')
cbar1.ax.tick_params(which = "major" ,direction='in',labelsize=FS[3], length = 3, width = 0.5)
cbar1.ax.minorticks_off()
cbar1.ax.set_xlabel('Node temperature [$^{\circ}$C]', rotation=0, fontsize=FS[4], labelpad=5)
cbar1.locator = ticker.MultipleLocator(2)
cbar1.update_ticks()
cbar1.outline.set_linewidth(0.5)

# colorbar 2 ---------------------------------------------------
cbar_height = 0.016 #horizontal
cbar_dist_v = 0.16; # vertical colorbar distance from bbox edge

# vertical colorbars 
# colorbar2 heatflux  
bbox1 = ax[0,0].get_position() # get the normalized axis original position 
bbox3 = ax[0,1].get_position() # get the normalized axis original position 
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
# plt.close()