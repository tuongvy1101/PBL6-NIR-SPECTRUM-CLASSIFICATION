import torch
from rest_framework.response import Response
from rest_framework.decorators import api_view
from .serializers import SpectrumSerializer
from preprocess import NIRDataset, get_spectrum, load_model
from constant import PATH_WEIGHT 


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
dtype= torch.float16 if torch.cuda.is_available() else torch.float32 

model = load_model(PATH_WEIGHT)
model = model.to(device, dtype = dtype)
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