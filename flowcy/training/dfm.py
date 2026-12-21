import torch 
import torch.nn as nn

from lightning import LightningModule

from bionemo.moco.distributions.prior import DiscreteMaskedPrior
from bionemo.moco.distributions.time import UniformTimeDistribution
from bionemo.moco.interpolants import DiscreteFlowMatcher
from bionemo.moco.schedules.inference_time_schedules import LinearInferenceSchedule

from model.flowcy import FlowCyModel


class DiscreteFlow(LightningModule):
    def __init__(self, tokens:torch.tensor, time:torch.tensor, d_model:int, 
                 d_time:int, num_layer:int, num_head:int, is_conditional:bool):
        super().__init__()
        self.tokens = tokens

        self.model = FlowCyModel(tokens, time, d_model, d_time, num_layer, num_head, is_conditional) ######
        self.dfm = DiscreteFlowMatcher()


    def training_step(self, x):
        """
        return the loss
        """

        logit = self.model.forward()
        loss = nn.functional.cross_entropy(logit, x)
        return loss


    def validation_step(self):
        return 


    def predict_step(self):
        return 


    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        return optimizer


    def interpolate(self):
        """
        compute x(t)
        """
        return self.dfm.interpolate()


    def loss(self):
        """
        cross entropy loss
        total_loss = loss_cytokine + loss_conditional
        """
        return self.dfm.loss()
        

    def sample(self):
        """
        euler step sampling 
        """
        return self.dfm.step()