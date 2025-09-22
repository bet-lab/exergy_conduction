import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import proplot as pplt
from matplotlib.font_manager import FontProperties as FP
import matplotlib.colors as mcolors


# Function
def cm2in(value):
    return value/2.54

def K2D(Kelvin):
    Degree = Kelvin - 273.15
    return Degree

def D2K(Degree):
    Kelvin = Degree + 273.15
    return Kelvin


# font setting
fs = 10
label_fs = fs+1
axis_fs =fs-1
legend_fs = fs-2
annotation_fs = fs-0.5


# Unit change 
d2h = 24
h2m = 60
h2s = 3600
s2h = 1/3600
m2s = 60  
s2m = 1/60
m2cm = 100     


# Time variable
TSI = 360 # Time Showing Interval [s]
dt = 10   #Time step [s] 
PST = 120 #PS:Pre Simulation Time [h]
EST = 144 #TS:End Simulation Time [h]
ST = EST - PST #Simulation Time [h]

Nt = int(EST*h2s/dt) # Number of time steps [-]
dt_lst_sec = np.array([dt*i for i in range(Nt+1)]) #time step list [t1,t2,..., tN]
dt_lst_min = dt_lst_sec*s2m;  # Minute
dt_lst_hour = dt_lst_sec*s2h; # Hour

N_PST = int(PST*h2s/dt) # Number of pre-simulation time steps
N_EST = int(EST*h2s/dt) # Number of total simulation time steps


# Data import
filedir = "..\Data"
filename = f"Run3.SameAlphaTemp_0.csv"
T1 = pd.read_csv(f'{filedir}\Run3.SameAlpha_T1.csv', index_col=False)
T2 = pd.read_csv(f'{filedir}\Run3.SameAlpha_T2.csv', index_col=False)
Xc1 = pd.read_csv(f'{filedir}\Run3.SameAlpha_U_CXcR1.csv', index_col=False)
Xc2 = pd.read_csv(f'{filedir}\Run3.SameAlpha_U_CXcR2.csv', index_col=False)\

Temp = [K2D(T1),K2D(T2)]
Xc = [Xc1,Xc2]

# xpos, ypos
time_hour_int = dt_lst_hour[N_PST:N_EST+TSI:TSI]
tint = 1 # time interval
lint = 1 # length interval

SLI = T1.shape[1] #System Length Index [-] 
x = np.arange(0,SLI,1)   # x coordinate nodes
y = time_hour_int

x_pos1, y_pos1 = np.meshgrid(x, y)
x_pos2, y_pos2 = np.meshgrid(x, y)

x_pos = [x_pos1,x_pos2]
y_pos = [y_pos1,y_pos2]


# temperature field 
temp1_hourly = Temp[0][::TSI] # slicing
temp2_hourly = Temp[1][::TSI] # slicing
temp_hourly = [temp1_hourly,temp2_hourly,]


nrows = 1
ncols = 2
nfigs = nrows*ncols

# subplot  
fig, ax = plt.subplots(nrows, ncols, sharex=True, sharey=False, figsize=(cm2in(21.5),cm2in(16)), 
                        facecolor='w', edgecolor='k', squeeze=False, dpi =600)

# axis limit
MRX = 0.035 # Margin Ratio for x axis
MRY = 0.05 # Margin Ratio for y axis

xmin = [0]*nfigs
xmax = [SLI]*nfigs
xint = [5]*nfigs
xmar = [SLI*MRX]*nfigs

ymin = [PST]*nfigs
ymax = [EST]*nfigs 
yint = [6]*nfigs
ymar = [ST*MRY]*nfigs

np.arange(0, SLI+5, 5).tolist()

for ridx in range(nrows):
     for cidx in range(ncols):
        idx = ncols*ridx + cidx
        # temperature field
        norm = mcolors.Normalize(vmin = 10, vmax = 30) # colorbar limit
        tf = ax[ridx,cidx].imshow(temp_hourly[idx], 
                            aspect='auto', extent=[0,SLI,
                                                   PST-tint/2,EST+tint/2], 
                            cmap="OrRd", norm=norm, alpha=1.0, origin='lower') # YlOrRd

        ax[0,cidx].set_xlabel('x coordinate [cm]', fontsize = label_fs)
        ax[ridx,0].set_ylabel('Elapsed time [h]', fontsize = label_fs)

        ax[ridx,cidx].grid(False)
        idx = ridx*ncols + cidx
        ax[ridx,cidx].tick_params(direction='in', labelsize=axis_fs, which='major', length=3,  width=0.5 ,pad=3.5)
        ax[ridx,cidx].tick_params(direction='in', labelsize=axis_fs, which='minor', length=1.5,width=0.25,pad=3.5)
        
        # xlim ylim 
        ax[ridx,cidx].set_xlim(xmin[idx]-xmar[idx], xmax[idx]+xmar[idx])
        ax[ridx,cidx].set_ylim(ymax[idx]+ymar[idx], ymin[idx]-ymar[idx])     
        
        # tick setting
        # number of major ticks
        # ax[ridx,cidx].xaxis.set_major_locator(ticker.MaxNLocator(6))
        # ax[ridx,cidx].yaxis.set_major_locator(ticker.MaxNLocator(5))
        
        # ax[ridx,cidx].set_xticks(np.arange(xmin[idx], xmax[idx]+xint[idx], xint[idx])) 
        ax[ridx,cidx].set_xticks(np.arange(0, SLI+5, 5).tolist()) 
        ax[ridx,cidx].set_yticks(np.arange(ymin[idx], ymax[idx]+yint[idx], yint[idx])) 

        # # tick decimal
        # ax[ridx,cidx].xaxis.set_major_formatter(ticker.FormatStrFormatter('%0.'+xtick_decimal[idx]+'f'))
        # ax[ridx,cidx].yaxis.set_major_formatter(ticker.FormatStrFormatter('%0.'+ytick_decimal[idx]+'f'))
        
        # replace xtick string 
        xtick_list = ax[ridx,cidx].get_xticks().tolist()
        ytick_list = ax[ridx,cidx].get_yticks().tolist()
        ax[ridx,0].set_xticklabels(xtick_list)
        ax[ridx,cidx].set_yticklabels(ytick_list)
        
        # number of minor ticks
        ax[ridx,cidx].xaxis.set_minor_locator(ticker.AutoMinorLocator(5))
        ax[ridx,cidx].yaxis.set_minor_locator(ticker.AutoMinorLocator(3))

        # grid 
#         grid line clipping https://matplotlib.org/users/dflt_style_changes.html
            
        # subplot annotation, https://matplotlib.org/gallery/text_labels_and_annotations/annotation_demo.html 
#        subplot_idx = '('+subplot_no[2*ridx+cidx]+')'
        # annotation
        subplot_no = list(map(chr,range(97,123)))
        case_name = [r'$\mathit{\alpha} = 1\times 10^{-6}~\mathrm{m^2/s}$ ($\mathit{k} = 1~\mathrm{W/(m\cdot K)}$,$~\mathit{C} = 1~\mathrm{MJ/(m^3\cdot K)})$',
                     r'$\mathit{\alpha} = 1\times 10^{-6}~\mathrm{m^2/s}$ ($\mathit{k} = 4~\mathrm{W/(m\cdot K)}$,$~\mathit{C} = 4~\mathrm{MJ/(m^3\cdot K)})$',]
        subplot_idx = '('+subplot_no[idx]+') ' + case_name[idx] #(a) + Internal
        ax[ridx,cidx].annotate(subplot_idx, xy=(.01, 1.04), xycoords='axes fraction',
            horizontalalignment='left', verticalalignment='top', fontsize=annotation_fs) 
                 
        # spine line width  
        for k in ['top','bottom','left','right']:
                ax[ridx,cidx].spines[k].set_visible(True)
                ax[ridx,cidx].spines[k].set_linewidth(0.5)
                ax[ridx,cidx].spines[k].set_color('k')
                
        # title_matrix = ['unsteady state', 'steady state'] + [""]*(nfigs-ncols)
        # title = ax[ridx,cidx].set_title(title_matrix[idx], fontdict={'fontsize': fs}, pad=20)
        # title.set_position((0.5,-1))

# plt.subplots_adjust(hspace=0.15, wspace = 0.08)
plt.subplots_adjust(wspace=0.18,hspace=0.12, 
                    left=0.07,
                    right=0.93,
                    bottom=0.22,
                    top=0.95)

# colorbar
cbar_width =  0.015 #vertical  
cbar_height = 0.015 #horizontal  
cbar_dist_v = 0.12; # vertical colorbar distance from bbox edge
cbar_dist_h = 0.03; # horizontal colorbar distance from bbox edge

# horizontal colorbars 
# colorbar1 temperature 
bbox1 = ax[0,0].get_position() # get the normalized axis original position 
bbox3 = ax[0,1].get_position() # get the normalized axis original position 
cb_ax1 = fig.add_axes([bbox1.x0, bbox1.y0-cbar_dist_v, bbox3.x1-bbox1.x0, cbar_height]) #[x_origin, y_origin, width, height]
cbar1  = fig.colorbar(tf, cax=cb_ax1, ax=ax[0,0], orientation='horizontal')
cbar1.ax.tick_params(which = "major" ,direction='in',labelsize=axis_fs, length = 3, width = 0.5)
cbar1.ax.minorticks_off()
cbar1.ax.set_xlabel('Node temperature [$^{\circ}$C]', rotation=0, fontsize=label_fs, labelpad=6)
cbar1.locator = ticker.MultipleLocator(2)
cbar1.update_ticks()
cbar1.outline.set_linewidth(0.5)
