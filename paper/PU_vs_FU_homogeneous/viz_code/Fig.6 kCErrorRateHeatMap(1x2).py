import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import warnings
import numpy as np
import pandas as pd
import matplotlib.colors as mcolors
from matplotlib.colors import LogNorm
from scipy.interpolate import interp2d
from matplotlib.ticker import LogLocator, ScalarFormatter, FuncFormatter
import os
warnings.filterwarnings("ignore")

# function
def cm2in(cm):
    return cm/2.54

def arr2df(arr):
    return pd.DataFrame(arr)

def custom_format(value):
    if value < 0.1:
        return f'{value:.2f}'  
    elif value < 1:
        return f'{value:.1f}'  
    else:
        return f'{value:.0f}'  

# font
subplot_no = list(map(chr,range(97,123)))
LW = np.arange(0.25, 5, 0.25)

# font setting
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
MJ2J = 10**6
J2MJ = 10**(-6)


# read the csv file
filedir = "../data"
Z_df = pd.read_csv(f"{filedir}/kCError.csv") # read the csv file
Z_arr = np.array(Z_df)
Z1 = Z_arr
Z2 = Z_arr[9:250,:] # k:0.1-2.5, C:1.0-5.0


# figure settings
int_k = 0.01
min_k = 0.01
max_k = 100

int_C = 10**4*J2MJ
min_C = 10**6*J2MJ
max_C = 5*10**6*J2MJ


# material dictionary
# Thermal conductivty: https://www.engineeringtoolbox.com/thermal-conductivity-d_429.html
# Specific heat capacity: https://www.engineeringtoolbox.com/specific-heat-capacity-d_391.html
# Density: https://www.engineeringtoolbox.com/density-solids-d_1265.html
# Volume heat capacity: https://energyeducation.ca/encyclopedia/Thermal_mass
# Volume heat capacity: https://en.wikipedia.org/wiki/Table_of_specific_heat_capacities
material_dict = {
    'Wood':  {'name': 'Wood', 'k': 0.19, 'C': 1.47*10**6*J2MJ}, # k: 0.17(Wood, oak), C:(2100[J/kgK]*700[kg/m3])=1.47*10**6
    'Brick': {'name': 'Brick', 'k': 0.6, 'C': 2.1*10**6*J2MJ}, # k:0.6-1.0(Brickwork, common (Building Brick)), C: 2.018
    'Concrete': {'name': 'Concrete', 'k': 1.4, 'C': 2.1*10**6*J2MJ}, #k: 1.0-1.8(Concrete, dense), C: 2.1
    'Glass': {'name': 'Glass', 'k': 0.96, 'C': 2.1*10**6*J2MJ}, # k: 0.96(Glass, window), C: 2.1
    'Rubber': {'name': 'Rubber', 'k': 0.12, 'C': 1.5*10**6*J2MJ}, # k: 0.13(Rubber, natural), C:(1500[J/kgK]*920[kg/m3])=1.38*10**6
    'Marble': {'name': 'Marble', 'k': 2.1, 'C': 2.5*10**6*J2MJ}, # k: 2.08-2.94(Marble), C: (880[J/kgK]*2700[kg/m3])= 2.376*10**6
    'Water': {'name': 'Water', 'k': 0.6, 'C': 4.2*10**6*J2MJ}, # k: 0.6(Water), C: 4.2
    'Carbon': {'name': 'Carbon', 'k': 0.3, 'C': 1.6e6*J2MJ}, # k: 0.3(Carbon), C: (710[J/kgK]*2267[kg/m3])=1.61e6
    'Tin': {'name': 'Tin', 'k': 67, 'C': 1.55e6*J2MJ}, # k: 67(Tin), C: (230[J/kgK]*6787[kg/m3])=1.56e6
    'Steel': {'name': 'Steel', 'k': 45, 'C': 3.6e6*J2MJ}, # k: 50.2(Steel, mild), C: (486[J/kgK]*7850[kg/m3])=3.8e6
    'Nickel': {'name': 'Nickel', 'k': 85, 'C': 3.6e6*J2MJ}, # k: 90.9(Nickel), C: (444[J/kgK]*8900[kg/m3])=3.95e6
    'Bronze': {'name': 'Bronze', 'k': 60, 'C': 3.5e6*J2MJ}, # k: 60(Bronze), C: (377[J/kgK]*8900[kg/m3])=3.35e6
    'Titanium': {'name': 'Titanium', 'k': 22, 'C': 2.3e6*J2MJ}, # k: 22(Titanium), C: (523[J/kgK]*4506[kg/m3])=2.35e6
    'Stainless steel': {'name': 'Stainless steel', 'k': 16, 'C': 4.0*10**6*J2MJ}, # k: 16(Stainless steel), C: (500[J/kgK]*8000[kg/m3])=4.0*10**6
    # 'gold': {'name': 'Gold', 'k': 315, 'C': 1.3*10**6*J2MJ}, # k: 315(Gold), C: (129[J/kgK]*19320[kg/m3])=2.49*10**6
    # 'silver': {'name': 'Silver', 'k': 429, 'C': 2.4*10**6*J2MJ}, # k: 429(Silver), C: (235[J/kgK]*10500[kg/m3])=2.47*10**6
    # 'Asphalt': {'name': 'Asphalt', 'k': 0.75, 'C': 1.9*10**6*J2MJ}, #k: 0.75(Asphalt), C:(920[J/kgK]*2360[kg/m3])=2.171*10**6
    # 'Paraffin wax': {'name': 'Paraffin wax', 'k': 0.25, 'C': 2.1*10**6*J2MJ}, # k: 0.25(Paraffin wax), C:
    # 'Silica': {'name': 'Silica', 'k': 1.3, 'C': 1.6*10**6*J2MJ},
    # 'Gypsum board': {'name': 'Gypsum board', 'k': 0.17, 'C': 1.1*10**6*J2MJ},
    # 'Polyurethane foam': {'name': 'Polyurethane foam', 'k': 0.02, 'C': 0.04*10**6*J2MJ},
    # 'Cellulose insulation': {'name': 'Cellulose insulation', 'k': 0.04, 'C': 0.3*10**6*J2MJ},
    # 'Ceramics': {'name': 'Ceramics', 'k': 1.5, 'C': 2*10**6*J2MJ},
    # 'Plastic': {'name': 'Plastic', 'k': 0.2, 'C': 1*10**6*J2MJ},
    # 'Epoxy': {'name': 'Epoxy', 'k': 0.2, 'C': 1.1*10**6*J2MJ},
    # 'Limestone': {'name': 'Limestone', 'k': 1.3, 'C': 2.2*10**6*J2MJ},
    # 'Quartz': {'name': 'Quartz', 'k': 1.3, 'C': 1.96*10**6*J2MJ},
}
# material_dict = {
#     'Wood':  {'name': 'Wood', 'k': 0.12, 'C': 1.2e6*J2MJ}, # k: 0.12(Wood, oak), C: (1400[J/kgK]*850[kg/m3])=1.19e6
#     'Brick': {'name': 'Brick', 'k': 0.7, 'C': 1.4e6*J2MJ}, # k: 0.6-1.0(Brickwork, common), C: (840[J/kgK]*1680[kg/m3])=1.41e6
#     'Concrete': {'name': 'Concrete', 'k': 1.7, 'C': 2.2e6*J2MJ}, # k: 1.0-1.8(Concrete), C: (880[J/kgK]*2500[kg/m3])=2.2e6
#     'Glass': {'name': 'Glass', 'k': 1.05, 'C': 1.8e6*J2MJ}, # k: 1.05(Glass, window), C: (840[J/kgK]*2500[kg/m3])=2.1e6
#     'Rubber': {'name': 'Rubber', 'k': 0.16, 'C': 1.3e6*J2MJ}, # k: 0.16(Rubber, natural), C:(1600[J/kgK]*750[kg/m3])=1.2e6
#     'Marble': {'name': 'Marble', 'k': 2.1, 'C': 2.4e6*J2MJ}, # k: 2.1-2.94(Marble), C: (880[J/kgK]*2700[kg/m3])=2.4e6
#     'Water': {'name': 'Water', 'k': 0.6, 'C': 4.2e6*J2MJ}, # k: 0.6(Water), C: 4.2e6
#     'Tin': {'name': 'Tin', 'k': 67, 'C': 1.55e6*J2MJ}, # k: 67(Tin), C: (230[J/kgK]*6787[kg/m3])=1.56e6
#     'Carbon': {'name': 'Carbon', 'k': 0.3, 'C': 1.6e6*J2MJ}, # k: 0.3(Carbon), C: (710[J/kgK]*2267[kg/m3])=1.61e6
#     'Steel': {'name': 'Steel', 'k': 50.2, 'C': 3.6e6*J2MJ}, # k: 50.2(Steel, mild), C: (486[J/kgK]*7850[kg/m3])=3.8e6
#     'Nickel': {'name': 'Nickel', 'k': 90.9, 'C': 3.6e6*J2MJ}, # k: 90.9(Nickel), C: (444[J/kgK]*8900[kg/m3])=3.95e6
#     'Bronze': {'name': 'Bronze', 'k': 60, 'C': 3.5e6*J2MJ}, # k: 60(Bronze), C: (377[J/kgK]*8900[kg/m3])=3.35e6
#     'Titanium': {'name': 'Titanium', 'k': 22, 'C': 2.3e6*J2MJ}, # k: 22(Titanium), C: (523[J/kgK]*4506[kg/m3])=2.35e6
# }

def get_error_rate(k, C):
    return Z_df.iloc[int((k-min_k)*100), int((C-min_C)*100)]

get_error_rate(10, 4)

for key in material_dict: # print the error rate of the systems
    print(material_dict[key]['name'], round(get_error_rate(material_dict[key]['k'],material_dict[key]['C']),4))

# figure settings
nrow = 1
ncol = 2
nfigs = nrow*ncol


fig, ax = plt.subplots(nrow, ncol, sharex=False, sharey=False, figsize=(cm2in(21.5),cm2in(9.7)), 
                        facecolor='w', edgecolor='k', squeeze=False, dpi = 200)

xmin = [1]*nfigs
xmax = [max_C]*nfigs
xmar = [0]*nfigs
xint = [1]*nfigs

ymin = [min_k,0.1]*nfigs
ymax = [max_k,2.5]*nfigs 
ymar = [0]*nfigs # yint[i]/6
yint = [0.1,0.6]*nfigs

# figure settings 
for ridx in range(nrow):
    for cidx in range(ncol):
        idx = ridx*ncol + cidx
        

        # error field
        Z_lst = [Z1,Z2]

        # X, Y meshgrid
        X = np.linspace(xmin[idx],xmax[idx],Z_lst[idx].shape[1])
        Y = np.linspace(ymin[idx],ymax[idx],Z_lst[idx].shape[0])

        # imshow plot
        norm = mcolors.Normalize(vmin = 0, vmax = 90) # colorbar limit
        ef = ax[ridx,cidx].imshow(Z_lst[idx], aspect='auto', extent=[xmin[idx]-int_C/2,xmax[idx]+int_C/2,
                                                                     ymin[idx]-int_k/2,ymax[idx]+int_k/2], 
                            cmap='Blue9', norm=norm,origin="lower") # "GnBu", "Blue9", "Blue7", "Green5", BuGn
        
        # ax[ridx,cidx].axhline(0.1, color=tw_colors['amber'][400], linestyle='-', linewidth=0.5) # 0.1 W/mK
        # ax[ridx,cidx].axhline(2.5, color=tw_colors['amber'][400], linestyle='-', linewidth=0.5) # 2.5 W/mK
        
        
        # contour plot
        contour_level1 = [0.01] + [0.1] + [1.0, 5.0]
        contour_level2 = [10*(i+1) for i in range(8)]
        contour_levels = contour_level1 + contour_level2
        contour_num1 = len(contour_level1)
        contour_num2 = len(contour_level2)

        contour_linewidths = [0.2]*contour_num1 + [0.8] + [0.2]*contour_num2
        colors = ['0.15']*contour_num1 + [tw_colors['red'][500]] + ['0.15']*contour_num2
        contour = ax[ridx,cidx].contour(X, Y, Z_lst[idx], levels=contour_levels, colors=colors, linewidths=contour_linewidths)
        ax[ridx,cidx].clabel(contour, inline=True, fontsize=clabel_fs, fmt = custom_format)
        
        # material scatter plot
        for key in material_dict:
            ax[ridx,cidx].scatter(material_dict[key]['C'], material_dict[key]['k'], c='0.2', zorder=2, s=10, marker='o')
            ax[ridx,cidx].text(material_dict[key]['C']*0.97, material_dict[key]['k'], material_dict[key]['name'], 
                        ha="right", va='center', fontsize=text_fs, zorder=3, c='0.2')

        # axis label
        xlabels = ['Volumetric heat capacity [MJ/(m$^3{\cdot}$K)]']*nfigs
        ylabels = ['Thermal conductivity [W/(m${\cdot}$K)]']*nfigs
        ax[ridx,cidx].set_xlabel(xlabels[idx], fontsize=label_fs,labelpad=10)
        ax[ridx,0].set_ylabel(ylabels[idx], fontsize=label_fs,labelpad=10)

        # axis tick labe
        ax[ridx,cidx].tick_params(axis='x',direction='in', labelsize=tick_fs, which='major', length=3, width=0.5   ,pad=6,)
        ax[ridx,cidx].tick_params(axis='x',direction='in', labelsize=tick_fs, which='minor', length=3, width=0.5   ,pad=6,)
        ax[ridx,cidx].tick_params(axis='y',direction='in', labelsize=tick_fs, which='major', length=3, width=0.5   ,pad=6,)
        ax[ridx,cidx].tick_params(axis='y',direction='in', labelsize=tick_fs, which='minor', length=1.5, width=0.25 ,pad=6,)

        # scale
        scale_list = ['log','linear']
        ax[ridx,cidx].set_xscale(scale_list[idx])
        ax[ridx,cidx].set_yscale(scale_list[idx])

        # xlim ylim 
        ax[ridx,cidx].set_xlim(xmin[idx]-xmar[idx], xmax[idx]+xmar[idx])
        ax[ridx,cidx].set_ylim(ymin[idx]-ymar[idx], ymax[idx]+ymar[idx])
        
        # xticks, yticks
        xtick = np.arange(xmin[idx], xmax[idx]+xint[idx], xint[idx])
        ytick = np.arange(ymin[idx], ymax[idx]+yint[idx], yint[idx])
        ax[ridx,1].set_xticks(np.round(xtick,2).tolist())
        ax[ridx,1].set_yticks(np.round(ytick,2).tolist())
        
        # number of minor ticks
        ax[ridx,0].xaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,), numticks=10))
        ax[ridx,0].xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(1, 10) * 0.1, numticks=10))
        ax[ridx,1].xaxis.set_minor_locator(ticker.AutoMinorLocator(1))
        ax[ridx,1].yaxis.set_minor_locator(ticker.AutoMinorLocator(1))

        # formatter
        ax[ridx,0].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.0f}')) # no decimal
        ax[ridx,0].xaxis.set_minor_formatter(FuncFormatter(lambda x, _: f'{x:.0f}')) # no decimal
        ax[ridx,1].yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.1f}')) # no decimal
        

        # grid
        ax[ridx,cidx].grid(False); 

        # subplot
        case_name = ["Log scale", "Linear scale (0.1\u20132.5 W/(m${\cdot}$K) enlarged)"]
        subplot_idx = '('+subplot_no[idx]+') ' + case_name[idx] #(a) + Internal
        ax[ridx,cidx].annotate(subplot_idx, xy=(.01, 1.065), xycoords='axes fraction',
            horizontalalignment='left', verticalalignment='top', fontsize=fs)       
                
        # spine line width  
        for k in ['top','bottom','left','right']:
                ax[ridx,cidx].spines[k].set_visible(True)
                ax[ridx,cidx].spines[k].set_linewidth(0.5)
                ax[ridx,cidx].spines[k].set_color('k')

plt.tight_layout(h_pad=0 ,w_pad= 1.5)
fig.subplots_adjust(left=0.08,right=0.89,
                    top=0.90 ,bottom=0.17, hspace=0.5, wspace=0.35) # make space for additional colorbar

# colorbar
cbar_width =  0.015  # vertical  
cbar_height = 0.015  # horizontal  
cbar_dist_v = 0.085; # vertical colorbar distance from bbox edge
cbar_dist_h = 0.028; # horizontal colorbar distance from bbox edge

# horizontal colorbars 
# colorbar1 temperature 
bbox = ax[0,1].get_position() # get the normalized axis original position 
cb_ax = fig.add_axes([bbox.x1+cbar_dist_h, bbox.y0, cbar_width, bbox.y1-bbox.y0]) #[x_origin, y_origin, width, height]
cbar1  = fig.colorbar(ef, cax=cb_ax, ax=ax[0,0], orientation='vertical') 
cbar1.ax.tick_params(direction='in',labelsize=tick_fs, length=3, width=0.5, pad=3)
cbar1.ax.minorticks_off()
cbar1.locator = ticker.MultipleLocator(10)
cbar1.ax.set_ylabel('Error ratio [%]', rotation=90, fontsize=tick_fs, labelpad=10)
cbar1.outline.set_linewidth(0.5)

# save figure
file_path = '../Figure'
file_name = os.path.basename(__file__)
figname = file_name
plt.savefig(file_path + '/' + figname + '.svg', dpi=600)
plt.savefig(file_path + '/' + figname + '.png', dpi=600)

