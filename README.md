<h1> Index TTS Readme </h1>

### prepare environment
```bash
conda create -n index-tts python=3.10
conda activate index-tts
conda install -c conda-forge ffmpeg

pip install torch torchvision torchaudio
pip install -e .
pip install -U "ray[serve]"
```



### model download
```bash
sh model_download.sh
```


### start server
```bash
python Ray_server.py --num_replicas=5 \
    --total_num_gpus=1 \
    --max_batch_size=4 \
    --batch_wait_timeout_s=0.05 \
    --server_port=8888 \


### or edit the details in start_ray_server.sh
bash start_ray_server.sh
```

#### Configs:
|  args                 | useage                                            | dtype  | default |
|  ----                 | ----                                              | ----   |   ----  |
| num_replcas           | model replicas for inference on one server        |  int   |   2     |
| total_num_gpus        | total number of gpus to use on one server         |  int   |   1     |
| max_batch_size        | max batch size use for batching on each replica   |  int   |   8     |
| batch_wait_timeout_s  | seconds to wait for batching the data             | float  |   0.05  |
| server_port           | service port number                               |  int   |   8888  |
| load-zh-normal        | use custom service for zh/en model or not         |  bool  |   False |
| load-zh-stream        | use streaming service for zh/en model or not      |  bool  |   False |
| load-yue-normal       | use custom service for yue model or not           |  bool  |   False |
| load-yue-stream       | use streaming service for yue model or not        |  bool  |   False |

### api tester


### Server Runing Situation:
### BaseURL: http://10.233.120.4:8888

<mark>
（集群内部访问地址，建议将后端服务放在集群上调用该模型接口，这样可以省去多模型之间的网络延时。该端口已通过 Service 服务映射到 32201。如果需要代理转发出集群访问，需要自行配置代理转发。）
</mark>

#### Quick Test
```bash
curl http://10.233.120.4:8888/test_server
```
please change the host address and port number according to your configurations.

The server will return  {"message":"Connect to Server"} if you can access the server successfully.


#### Single Sentence Test
```bash
python use_inference_api.py  --server_port=8888 \
    --text="This is a test for TTS server" \
    --user_name="chatgpt_man" \
```
<ul>
    <l1><b>server_port:</b> the port service is deployed</l1>
    <br/>
    <l1><b>text:</b></l1>
    <br/>
    <l1><b>max_batch_size:</b> max number of batch size use for batching on each replica</l1>
    <br/>
    <l1><b>batch_wait_timeout_s:</b> seconds to wait for batching the data</l1>
</ul>


#### Concurrent Sentence Test
```bash
python run_simultaneous_scripts.py --server_port=8888 \
    --server_addr="localhost"
```


#### Register User Voice

##### API Details
```
/test_server
Method: GET
```
test if the server can be successfully accessed

```
/register_user
Method: POST
Parameters:
    - "user_name": string
    - "audio_base64": base64

Successful Returns:
    - "message": "User registered successfully"
    - "user_name": string
    - "audio_file": string (saved audio file path)
    - "file_size": int (audio file size)
```

```
/stream_inference
Method: POST
Parameters:
    - "text": string
    - "lang": "EN"/"ZH"/"yue"
    - "user_name": string

Successfully Returns:
    - StreamResponse: audio data
```