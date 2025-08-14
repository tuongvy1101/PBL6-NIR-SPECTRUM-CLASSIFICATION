from django.shortcuts import render

# Create your views here.
import torch
from rest_framework.response import Response
from rest_framework.decorators import api_view
from .serializers import SpectrumSerializer
from model.Model import Model  # Đảm bảo đường dẫn đúng tới mô hình của bạn

# Tải mô hình đã được huấn luyện
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = Model(channel_size=32, patch_size=4, num_layers=6, embedding_dim=128, num_heads=8, hidden_dim=256, dropout=0.1, num_classes=4, type_mlp='Dual')
model.load_state_dict(torch.load('D:\\PBL6\\spectral_classification\\model\\checkpoints\\32_6_8_Dual_92.092_47_ckpt.pth', map_location=device))
model = model.to(device)
model.eval()

@api_view(['POST'])
def classify_spectrum(request):
    # Parse input data
    serializer = SpectrumSerializer(data=request.data)
    if serializer.is_valid():
        spectrum_data = serializer.validated_data['data']

        # Convert the input data to a tensor
        spectrum_tensor = torch.tensor(spectrum_data, dtype=torch.float32).unsqueeze(0).to(device)

        # Perform the prediction
        with torch.no_grad():
            output = model(spectrum_tensor)
            prediction = output.argmax(dim=1).item()

        # Return the prediction result
        return Response({'prediction': prediction})
    else:
        return Response(serializer.errors, status=400)
