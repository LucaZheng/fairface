import os
import torch
import torch.nn as nn
import torchvision

# race classification model initializer
def ff_race_classification(device):
    # initialize fairface model
    model_fair_7 = torchvision.models.resnet34(pretrained=True)
    model_fair_7.fc = nn.Linear(model_fair_7.fc.in_features, 18)
    model_fair_7.load_state_dict(torch.load('models/res34_fair_align_multi_7_20190809.pt', map_location=device))
    model_fair_7 = model_fair_7.to(device)
    model_fair_7.eval()

    return model_fair_7