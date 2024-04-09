
This code can be run in two ways:
1. Using python file and conda environment
2. Using python notebook in Google colab or Jupyter
-------------------------------------------------------------------
****1. Using python file and conda environment:****
   - First install conda using https://conda.io/projects/conda/en/latest/user-guide/install/index.html
   - Create a virtual env in conda using : $conda create -n envname python=x.x anaconda
   - Activate the env using: $conda activate envname
   - Install all required dependencies listed the requirements.txt file, using $pip -r install requirements.txt
   - Go to main/models/yolo/ and verify the data.yml is present and updated
   - Train the model using the command: $yolo task=detect mode=train model=yolov8s.pt data={dataset.location}/data.yaml epochs=300 imgsz=800 plots=True
   - Verify the results
-------------------------------------------------------------------
****2. Using Python notebook:****
   - Open the python notebook - Seed_Classification_and_Detection_using_YOLOv8.ipynb in Google colab or Jupyter.
   - Run the python notebook and verify the results
