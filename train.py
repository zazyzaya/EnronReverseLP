import torch 

from models.tgcn import TGCN 



OVERPRICED = 118    # Week where Fortune article calls Enron overpriced
RESIGNATION = 141   # Week at which Skilling resigns. 
BANKRUPT = 157      # Week they file for bankruptcy 
END = 160           # End of 2001, emails thin out. Almost everyone gone. 