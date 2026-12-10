
#This section is used to generate ONNX file that are usable for Zk-torch and Ezkl.

For this to work, run the training script found in the parent directory. For the sake of understandability ONNX_zktorch.py was moved from the parent directory for storage. 
For it to function it must be moved to the parent directory and then run with an arguement corosponding to the model. (logistic, credit_s, credit_m, credit_l) 
It will then output a .ONNX and an input file. These will be inputted into the config.yaml that zktorch uses. For using zktorch please visit their github and follow 
their setup instructions.
Provided are our config.yaml as an example and our challenge file. Config will need to have its paths updated to match taht of the runners file system for the location
of the .ONNX, the input.json file, and the challenger file.
