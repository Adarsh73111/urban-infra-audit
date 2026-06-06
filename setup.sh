#!/bin/bash
set -e

echo "=========================================="
echo " Urban Infrastructure Audit System Setup"
echo "=========================================="

if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is required"
    exit 1
fi

echo "Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo "Setting up directories..."
mkdir -p models/checkpoints logs data/raw data/processed data/annotations data/faiss_index

if [ ! -f ".env" ]; then
    echo "Creating .env file..."
    cat > .env << 'ENVEOF'
AWS_REGION=ap-south-1
AWS_ACCESS_KEY_ID=your_access_key_here
AWS_SECRET_ACCESS_KEY=your_secret_key_here
S3_RAW_IMAGES_BUCKET=urban-infra-raw-images
ENVEOF
    echo "Please update .env with your AWS credentials"
fi

echo "Building FAISS vector store..."
cd src/rag_pipeline && python3 vector_store.py && cd ../..

echo ""
echo "Setup complete! Next steps:"
echo "1. Update .env with your AWS credentials"
echo "2. Add your trained model to models/checkpoints/best_model_v2.pth"
echo "3. Run: source venv/bin/activate"
echo "4. Run: cd src/api && python3 main.py"
echo "5. Open: http://localhost:3000"
