import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.colors as mcolors
from matplotlib.font_manager import FontProperties as FP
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

time_hour_int = np.arange(PST,TST+1,1)
tint = time_hour_int[1]-time_hour_int[0]

## Thickness
ConThick = 15
InsThick = 5
TotalThick = ConThick + InsThick
pushcm = 5
pushnum = int(1+ConThick/pushcm)

## node name
node_name_BC = ["0 cm"] + [f"{i+0.5} cm" for i in range(0,TotalThick)] + [f"{TotalThick} cm"] 
node_name = [f"{i+0.5} cm" for i in range(0,TotalThick)]
interface_name = [f"{i} cm" for i in range(0,TotalThick+1)]



## Data uploading
data_file_path = "../output"
thin_int  = int(h2s/dt) # 1 hour thinned interval
FU_W1_XcR = pd.read_excel(f"{data_file_path}/FU_W1.xlsx", sheet_name='XcR')[::thin_int]
FU_W4_XcR = pd.read_excel(f"{data_file_path}/FU_W4.xlsx", sheet_name='XcR')[::thin_int] 

PU_W1_XcR = pd.read_excel(f"{data_file_path}/PU_W1.xlsx", sheet_name='XcR')[::thin_int]
PU_W4_XcR = pd.read_excel(f"{data_file_path}/PU_W4.xlsx", sheet_name='XcR')[::thin_int]

DF_list = [PU_W1_XcR, PU_W4_XcR, FU_W1_XcR, FU_W4_XcR]



# Plot ====================================================================================================
nrows = 2
ncols = 2
nfigs = nrows*ncols

fig, ax = plt.subplots(
    nrows, ncols, 
    sharex=True, sharey=True, 
    figsize=(cm2in(21.5),cm2in(13.5*2)), 
    facecolor='none', edgecolor='k',
    squeeze=False,
    dpi = 300,
    )

# tick settings 
xmin = [-0.25]*nfigs
xmax = [TotalThick+0.25]*nfigs
xint = [5]*nfigs
xmar = [0.25]*nfigs

ymin = [PST]*nfigs
ymax = [TST]*nfigs 
yint = [6]*nfigs
ymar = [tint*0.95]*nfigs
cmax = 0.09


# plot
for ridx in range(nrows):
    for cidx in range(ncols): 

        # figure index 
        idx = ncols*ridx + cidx
        N = DF_list[idx].shape[1]
        norm = mcolors.Normalize(vmin = 0, vmax = cmax)

        im = ax[ridx,cidx].imshow(
        DF_list[idx],
        cmap='dm.BuPu',
        norm=norm,
        extent=[0, N, ymin[idx]-0.5, ymax[idx]+0.5],
        aspect='auto',
        interpolation='none',
        origin='lower',
        )

        # tick limitation
        ax[ridx,cidx].set_xlim(xmin[idx]-xmar[idx], xmax[idx]+xmar[idx])
        ax[ridx,cidx].set_ylim(ymin[idx]-ymar[idx], ymax[idx]+ymar[idx])
        
        # label 
        ax[1,cidx].set_xlabel('x coordinate [cm]', fontsize = FS[4])
        ax[ridx,0].set_ylabel('Elapsed time [h]',  fontsize = FS[4])
        
        # annotation
        subplot_no = list(map(chr,range(97,123)))
        case_name = ['PU-CI', 'PU-IC', 'FU-CI', 'FU-IC']
        subplot_idx = '('+subplot_no[idx]+') ' + case_name[idx] #(a) + Internal
        ax[ridx,cidx].annotate(subplot_idx, xy=(.01, 1.01), xycoords='axes fraction',
            horizontalalignment='left', verticalalignment='bottom', fontsize=FS[2]) 
        
        # tick params
        ax[ridx,cidx].tick_params(direction='in', labelsize=FS[4], which='major', length = 2.5,  width=0.5, )
        ax[ridx,cidx].tick_params(direction='in', labelsize=FS[4], which='minor', length = 1.25, width=0.25)

        # set ticks
        ax[ridx,cidx].set_xticks(np.arange(0, DF_list[idx].shape[1]+5, 5)) 
        ax[ridx,cidx].set_yticks(np.arange(ymin[idx], ymax[idx]+yint[idx], yint[idx])) 
        ax[ridx,cidx].invert_yaxis()

        # minor ticks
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
                    right=0.93,
                    bottom=0.12,
                    top=0.975)
# fig.tight_layout(h_pad=5, w_pad=5)

# colorbar
cbar_width =  0.016 #vertical  
cbar_height = 0.010 #horizontal  
cbar_dist_v = 0.06; # vertical colorbar distance from bbox edge
cbar_dist_h = 0.03; # horizontal colorbar distance from bbox edge

# horizontal colorbars 
# colorbar1 temperature 
bbox1 = ax[1,0].get_position() # get the normalized axis original position 
bbox3 = ax[1,1].get_position() # get the normalized axis original position 
cb_ax1 = fig.add_axes([bbox1.x0, bbox1.y0-cbar_dist_v, bbox3.x1-bbox1.x0, cbar_height]) #[x_origin, y_origin, width, height]
cbar1  = fig.colorbar(im, cax=cb_ax1, ax=ax[0,0], orientation='horizontal') 
minor_locator = ticker.MultipleLocator(0.05)
cbar1.ax.xaxis.set_minor_locator(minor_locator)
cbar1.ax.tick_params(which = "major" ,direction='in',labelsize=FS[3], length = 3, width = 0.5)
cbar1.ax.minorticks_off()
# cbar1.locator = ticker.MaxNLocator(nbins=10)
cbar1.locator = ticker.MultipleLocator(0.01)
cbar1.ax.set_xlabel('Exergy consumption rate [W/m$^2$]', fontsize=FS[4])
cbar1.update_ticks()
cbar1.outline.set_linewidth(0.5)

file_path = '../figure'
file_name = os.path.basename(__file__)
figname = file_name
plt.savefig(file_path + '/' + figname +'.svg', dpi=600)
plt.savefig(file_path + '/' + figname +'.png', dpi=600)
# plt.close()