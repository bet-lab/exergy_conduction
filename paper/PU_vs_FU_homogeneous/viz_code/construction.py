import numpy as np

# Layer making class
class SetLayer:
    def __init__(self, L, dx, k, C):
        self.L = L # Length [m]
        self.dx = dx # dx [m]
        self.div = round(L/dx) # Number of division [-] 
        self.k = k # Thermal conductivity [W/mK]
        self.C = C # Volumetric heat capacity [J/m^3K]
        self.R = self.dx/k # Thermal resistance [m^2K/W]
        self.K = k/self.dx # Thermal conductance # [W/m^2K]
        self.alpha = k/C # Thermal diffusivity [m^2/s]

# Construction making class
class SetConstruction:
    def __init__(self, *layers):
        self.div_lst = [Lidx.div for Lidx in layers] # Division list
        self.layer_lst = list(layers) # Layer list
        self.lN = len(self.layer_lst) # Number of layers [-]
        self.N = sum(self.div_lst) # Number of nodes [-]

    def dx(self):
        dx = np.array([self.layer_lst[Lidx].dx for Lidx in range(self.lN) for _ in range(self.div_lst[Lidx])]) # dx [m]
        dx_L = np.array([dx[0]/2]+[(dx[i-1] + dx[i])/2 for i in range(1,self.N)])  
        dx_R = np.array([(dx[i] + dx[i+1])/2 for i in range(self.N-1)]+[dx[self.N-1]/2]) 
        return dx, dx_L, dx_R

    def K(self):
        R = np.array([self.layer_lst[Lidx].R for Lidx in range(self.lN) for _ in range(self.div_lst[Lidx])]) #Thermal resistance [m^2K/W]
        K = 1/R #Thermal conductance [W/m^2K]  
        K_L = 1/np.array([R[0]/2]+[(R[i-1] + R[i])/2 for i in range(1,self.N)]) #Left interface thermal conductance [W/m^2K]
        K_R = 1/np.array([(R[i] + R[i+1])/2 for i in range(self.N-1)]+[R[self.N-1]/2]) #Right interface thermal conductance [W/m^2K]
        return K, K_L, K_R
    
    def R(self):
        R = np.array([self.layer_lst[Lidx].R for Lidx in range(self.lN) for _ in range(self.div_lst[Lidx])]) #Thermal resistance [m^2K/W]
        R_L = np.array([R[0]/2]+[(R[i-1] + R[i])/2 for i in range(1,self.N)])   #Left interface thermal resistance [m^2K/W]
        R_R = np.array([(R[i] + R[i+1])/2 for i in range(self.N-1)]+[R[self.N-1]/2]) #Right interface thermal resistance [m^2K/W]
        return R, R_L, R_R
    
    def K_tot(self):
        R = np.array([self.layer_lst[Lidx].R for Lidx in range(self.lN) for _ in range(self.div_lst[Lidx])]) #Thermal resistance [m^2K/W]
        R_tot = np.sum(R) #Total thermal resistance [m^2K/W]
        K_tot = 1/R_tot
        return K_tot
    
    def R_tot(self):
        R = np.array([self.layer_lst[Lidx].R for Lidx in range(self.lN) for _ in range(self.div_lst[Lidx])]) #Thermal resistance [m^2K/W]
        R_tot = np.sum(R) #Total thermal resistance [m^2K/W]
        return R_tot
    
    def C(self):
        C = np.array([self.layer_lst[Lidx].C for Lidx in range(self.lN) for _ in range(self.div_lst[Lidx])]) #Volumetric heat capacity [J/m^3K]
        return C
    
