import torch
from torchvision import models


class MyVGG16(torch.nn.Module):
    def __init__(self, number_channel, type_fusion, number_modality, transfer_learning):
        """
        Create a VGG16 model
        :param number_channel: Int, the number of input channel in the model. If different from 3, need to change
        the 1st layer
        :param type_fusion: String, to identify which type of fusion is going to be used (only if there are
        multiple modalities)
        :param number_modality: Int, number of modalities that needs to be processed by the model
        :param transfer_learning: Boolean to indicate if transfer learning is used or not
        """
        super(MyVGG16, self).__init__()

        self.type_fusion = type_fusion
        self.number_modality = number_modality

        if transfer_learning:
            # Load pre-trained model
            try:
                model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
            except:
                model = models.vgg16(pretrained=True)
        else:
            model = models.vgg16(weights=None)

        # Features extraction layers
        self.features = model.features

        # Freeze convolutional layers weights if transfer learning
        if transfer_learning:
            self.features.requires_grad_(False)

        # For early fusion, we sent every modality in the same time in the same model
        if self.type_fusion == "early_fusion":
            number_channel = number_channel * number_modality

        # Check if we need to modify the number of input channel
        in_channel = self.features[0].in_channels
        if in_channel != number_channel:
            # Create a new layer
            tmp_layer = torch.nn.Conv2d(in_channels=number_channel,
                                        out_channels=self.features[0].out_channels,
                                        kernel_size=self.features[0].kernel_size,
                                        stride=self.features[0].stride,
                                        padding=self.features[0].padding,
                                        bias=True)
            tmp_layer.requires_grad_(True)
            self.features[0] = tmp_layer

        self.avgpool = model.avgpool

        # Classification layers
        self.classifier = model.classifier

        # For intermediate fusion, we merge every modality together after features extraction layers
        if self.type_fusion == "intermediate_fusion":
            temp_layer = torch.nn.Linear(in_features=self.classifier[0].in_features * self.number_modality,
                                         out_features=self.classifier[0].out_features)
            temp_layer.requires_grad_(True)
            self.classifier[0] = temp_layer

        # Final classifier when we use late_fusion. We will use all decisions for each modality
        if self.type_fusion == "late_fusion":
            self.final_classifier = torch.nn.Linear(2 * self.number_modality, 2)

        # 2 outputs in the output layer
        last_layer = torch.nn.Linear(in_features=4096, out_features=2)
        last_layer.requires_grad_(True)
        self.classifier[6] = last_layer

    def forward(self, x):
        # A single modality
        if self.number_modality == 1:
            x = self.features(x[0])
            x = torch.flatten(self.avgpool(x), start_dim=1)
            return self.classifier(x)

        # We have more than 1 modality, and we are doing early fusion
        elif self.type_fusion == "early_fusion":
            # Concatenate every tensor into 1 in channel dimension
            x = torch.cat(x, dim=1)
            x = self.avgpool(self.features(x))
            x = self.classifier(torch.flatten(x, start_dim=1))
            return x

        # We are doing intermediate fusion
        elif self.type_fusion == "intermediate_fusion":
            features_extracted = []
            # Every modality pass into features extraction layers
            for inputs_batch in x:
                x = self.features(inputs_batch)
                features_extracted.append(self.avgpool(x))
            # Flatten except the batch dimension and pass into classifier layers
            features_extracted = [torch.flatten(i, start_dim=1) for i in features_extracted]
            features = torch.cat(features_extracted, dim=1)
            return self.classifier(features)

        # We are doing late fusion
        else:
            final_decision = []
            for inputs_batch in x:
                res = self.avgpool(self.features(inputs_batch))
                res = torch.flatten(res, start_dim=1)
                final_decision.append(self.classifier(res))
            final_decision = [torch.flatten(i, start_dim=1) for i in final_decision]
            final_decision = torch.cat(final_decision, dim=1)
            return self.final_classifier(final_decision)
