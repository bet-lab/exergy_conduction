import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import warnings
import proplot as pplt
import numpy as np
import pandas as pd
import matplotlib.colors as mcolors
from scipy.interpolate import interp2d
import os
from tailwind_colors import tw_colors
warnings.filterwarnings("ignore")

def cm2in(cm):
    return cm/2.54

def custom_format(value):
    if value < 0.1:
        return f'{value:.2f}'  
    elif value < 1:
        return f'{value:.1f}'  
    else:
        return f'{value:.0f}'  

# font
subplot_no = list(map(chr,range(97,123)))

# font
fs = 10
label_fs = fs+0.5
tick_fs =fs-1
legend_fs = fs-2
annotation_fs = fs-0.5
text_fs = fs-3
clabel_fs = fs-3

# unit change 
day_to_hour = 24
hour_to_min = 60
hour_to_sec = 3600
min_to_sec = 60  
cm2m = 1/100

# figure settings
min_L = 2
max_L = 50
L_int = 1


min_alp = 0.1
max_alp = 5
alp_int = 0.1

# read the csv file
file_path = "../Data"
filename = "LenAlp_Error"
Z = pd.read_csv(file_path + '/' + filename + '.csv') # read the csv file

# interpolate the data
x = np.linspace(min_L,max_L,Z.shape[1])
y = np.linspace(min_alp,max_alp,Z.shape[0])
f = interp2d(x, y, Z, kind='quintic')

X = np.linspace(min_L,max_L,300)
Y = np.linspace(min_alp,max_alp,300)
Z_interped = f(X,Y)

# system dictionary
system_dict = {
    'P1': {'name': 'P1(10,1)', 'alp': 1.0, 'L': 10},
    'P2': {'name': 'P2(30,1)', 'alp': 1.0, 'L': 30},
    'P3': {'name': 'P3(30,4)', 'alp': 4.0, 'L': 30}}

def get_error_rate(L,alp):
    return Z.iloc[int((alp-min_alp)*10), int(L-min_L)]

for key in system_dict: # print the error rate of the systems
    print(system_dict[key]['name'], round(get_error_rate(system_dict[key]['L'],system_dict[key]['alp']),1))

get_error_rate(20, 1)





# figure settings
nrow = 1
ncol = 1
nfigs = nrow*ncol

# figure settings
fig, ax = plt.subplots(nrow, ncol, sharex=False, sharey=False, figsize=(cm2in(12),cm2in(9.7)), 
                        facecolor='w', edgecolor='k', squeeze=False, dpi = 600)

xmin = [2]*nfigs
xmax = [50]*nfigs
xint = [8]*nfigs
xmar = [0]*nfigs

ymin = [0.2]*nfigs
ymax = [5.0]*nfigs
yint = [0.8]*nfigs
ymar = [0]*nfigs # yint[i]/6

# figure settings 
for ridx in range(nrow):
    for cidx in range(ncol):
        idx = ridx*ncol + cidx

        # imshow plot
        norm1 = mcolors.Normalize(vmin = 0, vmax = 90)
        ef1 = ax[ridx,cidx].imshow(Z_interped, aspect='auto', extent=[2-L_int/2,50+L_int/2,
                                                             min_alp-alp_int/2,max_alp+alp_int/2], 
                            cmap='Blues9', norm=norm1, origin="lower", interpolation="spline16") # Error field  interpolation = "spline16"  
        
        # contour plot
        contour_level1 = [0.01] + [0.1] + [1.0, 5.0]
        contour_level2 = [10*(i+1) for i in range(8)]
        contour_levels = contour_level1 + contour_level2
        contour_num1 = len(contour_level1)
        contour_num2 = len(contour_level2)

        contour_linewidths = [0.2]*contour_num1 + [0.8] + [0.2]*contour_num2
        colors = ['0.15']*contour_num1 + [tw_colors['red'][500]] + ['0.15']*contour_num2
        contour = plt.contour(X,Y,Z_interped, levels=contour_levels, colors=colors, linewidths=contour_linewidths)
        ax[ridx,cidx].clabel(contour, inline=True, fontsize=clabel_fs, fmt=custom_format)

        # system scatter plot
        # for key in system_dict:
        #     ax[ridx,cidx].scatter(system_dict[key]['L'], system_dict[key]['alp'], c='0.2', zorder=2, s=12, marker='o')
        #     ax[ridx,cidx].text(system_dict[key]['L'], system_dict[key]['alp']-0.12, system_dict[key]['name'], 
        #                 ha="center", va='center', fontsize=9, zorder=3, c='0.2')
        
        # axis setting
        ax[ridx,cidx].set_xlabel('System length [cm]', fontsize=label_fs,labelpad=10)
        ax[ridx,0].set_ylabel('Thermal diffusivity [10$^{-6}$ m$^2$/s]', fontsize=label_fs,labelpad=10)

        # xlim ylim 
        ax[ridx,cidx].set_xlim(xmin[idx]-xmar[idx], xmax[idx]+xmar[idx])
        ax[ridx,cidx].set_ylim(ymin[idx]-ymar[idx], ymax[idx]+ymar[idx])

        # tick setting
        ax[ridx,cidx].tick_params(direction='in', labelsize=tick_fs, which='major', length=3, width=0.5 ,  pad=6)
        ax[ridx,cidx].tick_params(direction='in', labelsize=tick_fs, which='minor', length=1.5, width=0.25,pad=6)

        # set_xticks, set_yticks
        xtick = np.arange(xmin[idx], xmax[idx]+xint[idx], xint[idx])
        ytick = np.arange(ymin[idx], ymax[idx]+yint[idx], yint[idx])
        ax[ridx,cidx].set_xticks(np.round(xtick,2).tolist())
        ax[ridx,cidx].set_yticks(np.round(ytick,2).tolist())

        # decimal
        ax[ridx,cidx].xaxis.set_major_formatter(ticker.FormatStrFormatter('%0.0f'))
        ax[ridx,cidx].yaxis.set_major_formatter(ticker.FormatStrFormatter('%0.1f'))
        
        # number of minor ticks
        ax[ridx,cidx].xaxis.set_minor_locator(ticker.AutoMinorLocator(4))
        ax[ridx,cidx].yaxis.set_minor_locator(ticker.AutoMinorLocator(4))
        # subplot
        # subplot_idx = '('+subplot_no[idx]+') ' + case_name[idx] #(a) + Internal
        #ax[ridx,cidx].annotate(subplot_idx, xy=(.01, 1.03), xycoords='axes fraction',
            #horizontalalignment='left', verticalalignment='top', fontsize=fs) 

        # grid
        ax[ridx,cidx].grid(False); 
                 
        # spine line width  
        for k in ['top','bottom','left','right']:
                ax[ridx,cidx].spines[k].set_visible(True)
                ax[ridx,cidx].spines[k].set_linewidth(0.5)
                ax[ridx,cidx].spines[k].set_color('k')         

plt.tight_layout(pad = 1.7)
fig.subplots_adjust(right=0.80,
                    bottom=0.15) # make space for additional colorbar

# colorbar
cbar_width =  0.028 #vertical  
cbar_height = 0.015 #horizontal  
cbar_dist_v = 0.085; # vertical colorbar distance from bbox edge
cbar_dist_h = 0.038; # horizontal colorbar distance from bbox edge

# colorbar1 temperature 
bbox1 = ax[0,0].get_position() # get the normalized axis original position 
cb_ax1 = fig.add_axes([bbox1.x1+cbar_dist_h, bbox1.y0, cbar_width, bbox1.y1-bbox1.y0]) #[x_origin, y_origin, width, height]
cbar1  = fig.colorbar(ef1, cax=cb_ax1, ax=ax[0,0], orientation='vertical') 
cbar1.ax.tick_params(direction='in',labelsize=tick_fs, length=3, width=0.5, pad=3)
cbar1.ax.minorticks_off()
cbar1.locator = ticker.MultipleLocator(10)
cbar1.ax.set_ylabel('Error ratio [%]', rotation=90, fontsize=tick_fs, labelpad=10)
cbar1.outline.set_linewidth(0.5)

# save figure
figname = os.path.basename(__file__)
file_path = "../Figure"
plt.savefig(file_path + '/' + figname + '.svg', dpi=600)
plt.savefig(file_path + '/' + figname + '.png', dpi=600)


