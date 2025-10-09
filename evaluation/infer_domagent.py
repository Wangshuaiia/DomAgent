import os
import argparse
import torch.distributed as dist
import json
from vllm import LLM, SamplingParams
from datasets import Dataset
from transformers import AutoTokenizer
import torch.multiprocessing as mp
from openai import OpenAI
import sys
import os
import re
from datasets import load_dataset
import http.client
import json
import copy
from tqdm import tqdm
import multiprocessing
from time import sleep
import requests
from collections import defaultdict
import random
import requests
import time

# CUDA_VISIBLE_DEVICES=5



import re
from time import sleep
from openai import OpenAI
import requests
import json
import multiprocessing
from collections import defaultdict
from tqdm import tqdm



def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=str, default="")
    parser.add_argument("--start_sample", type=int, default=-1)
    parser.add_argument("--end_sample", type=int, default=100000)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--src_file", type=str, default="None")
    parser.add_argument("--gpu_id", type=str, default="0")
    parser.add_argument("--model_path", type=str, default="None")
    parser.add_argument("--gpu_memory_rate", type=float, default=0.95)
    parser.add_argument("--port", type=str, default="None")
    parser.add_argument("--temp", type=float, default=0.0)
    parser.add_argument("--prompt_type", type=str, default="None")
    return parser.parse_args()

def process_text(examples, tokenizer, type=None):
    question = examples["question"]
    retrieved_kg_info = examples.get("kg_info", "")
    retrieved_cases = examples.get("case_info", "")

    base_prompt_domagent = """The User provides a domain-specific coding task. 
The Assistant solves it by reasoning step-by-step and leveraging domain knowledge and similar cases.

Retrieved knowledge:
<|begin_of_kg|>
{kg_info}
<|end_of_kg|>

Retrieved cases:
<|begin_of_case|>
{case_info}
<|end_of_case|>

User: {question}
Assistant: <think>"""

    prompt = base_prompt_domagent.format(
        question=question,
        kg_info=retrieved_kg_info,
        case_info=retrieved_cases
    )
    examples["chat_prompt"] = prompt
    return examples


def main():
    print("=Begin="*10)
    args = parse_args()
    gpu_id = args.gpu_id
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    temp=args.temp
    port=args.port
    type=args.prompt_type
    model_path=args.model_path
    gpu_memory_rate=args.gpu_memory_rate

    data_ori_all = []
    with open(args.src_file, "r") as f:
        data_ori_all = []
        for i, line in enumerate(f):
            if args.start_sample <= i < args.end_sample:
                obj_ori=json.loads(line)
                data_ori_all.append(obj_ori)
            if i >= args.end_sample - 1:
                break

    print("All Data Length: ",len(data_ori_all))
    chunk_size = 20000
    chunk_num = len(data_ori_all) // chunk_size
    if len(data_ori_all) % chunk_size != 0:
        chunk_num += 1
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    llm = LLM(model=model_path, tensor_parallel_size=1, gpu_memory_utilization=gpu_memory_rate, trust_remote_code=True)

    for h in range(chunk_num):
        print("=="*80)
        print("Begin Chunk: ",h,"All: ",chunk_num)
        data_ori = data_ori_all[h*chunk_size:(h+1)*chunk_size]
        data=[]

        for i in range(len(data_ori)):
            for j in range(1):
                data.append(data_ori[i])

        data_keys = data[0].keys()
        data_keys = ["question" , "answer"]
        ds = Dataset.from_dict({key: [d[key] for d in data] for key in data_keys})
        print(len(ds))
        ds = ds.map(
            process_text,
            num_proc=16,
            fn_kwargs={"tokenizer": tokenizer,"type":type},
        )
        print(ds)

        stop_tokens = ["<|im_end|>", "<|endoftext|>", "</search_kg>", "</search_case>", "</answer>"]
        sampling_params = SamplingParams(temperature=temp, top_p=0.95, max_tokens=512, stop=stop_tokens)

        finished_all_list=[]

        continued_answer = copy.deepcopy(data)

        for k in range(16):

            if len(ds) ==0:
                break

            outputs = llm.generate(ds['chat_prompt'], sampling_params)

            finished_texts = []
            continued_texts = []
            continued_texts_kg = []
            continued_texts_case = []

            gen_finished_texts = []
            query_list_kg=[]
            query_list_case=[]

            for i, output in enumerate(outputs):

                prompt = output.prompt
                answer = continued_answer[i]["answer"]
                quesiton = continued_answer[i]["question"]
                gen_text_store = continued_answer[i]["gen_text_store"]
                stop_reason = output.outputs[0].stop_reason
                generated_text = output.outputs[0].text

                if k == 9: 
                    original_data = {
                            "question":quesiton,
                            "answer": answer,
                            "generated_text":generated_text,
                            "stop_reason_final": "many_retrieve",
                            "pred_ans": "I don't know."
                        }

                    finished_texts.append(original_data)
                    continue

                if "<answer>" in generated_text and stop_reason=="</answer>":
                    original_data = {
                    "question":quesiton,
                    "answer": answer,
                    "pred_ans": generated_text.split("<answer>")[-1].split("</answer>")[0],
                    "stop_reason_final": "finished",
                    "gen_text_store": gen_text_store + generated_text + "</answer>",
                }
                    # gen_finished_texts.append(original_data)
                    finished_texts.append(original_data)
                elif "<search_kg>" in generated_text and stop_reason=="</search_kg>": 
                    query = generated_text.split("<search_kg>")[-1].split("</search_kg>")[0]
                    query = query.replace('"',"").replace("'","").replace("\t"," ").replace("...","")
                    if query:
                        topk = 5
                        gen_finished_texts.append(None)
                        query_list_kg.append(query)

                        original_data = {
                            "chat_prompt":prompt + generated_text.strip(), 
                            "answer": answer,
                            "question":quesiton,
                            "stop_reason": stop_reason,
                            "gen_text_store": gen_text_store + generated_text.strip() 
                            }
                        continued_texts.append(original_data)
                    else:
                        original_data = {
                            "question":quesiton,
                            "answer": answer,
                            "gen_text_store": gen_text_store + generated_text.strip(),
                            "generated_text":generated_text,
                            "stop_reason_final": "query_inst_error",
                            "pred_ans": "I don't know."
                        }
                        finished_texts.append(original_data)
                
                elif "<search_case>" in generated_text and stop_reason=="</search_case>": 
                    query = generated_text.split("<search_case>")[-1].split("</search_case>")[0]
                    query = query.replace('"',"").replace("'","").replace("\t"," ").replace("...","")
                    if query:
                        topk = 5
                        gen_finished_texts.append(None)
                        query_list_case.append(query)

                        original_data = {
                            "chat_prompt":prompt + generated_text.strip(), 
                            "answer": answer,
                            "question":quesiton,
                            "stop_reason": stop_reason,
                            "gen_text_store": gen_text_store + generated_text.strip() 
                            }
                        continued_texts.append(original_data)
                    else:
                        original_data = {
                            "question":quesiton,
                            "answer": answer,
                            "gen_text_store": gen_text_store + generated_text.strip(),
                            "generated_text":generated_text,
                            "stop_reason_final": "query_inst_error",
                            "pred_ans": "I don't know."
                        }
                        finished_texts.append(original_data)
                else:
                    original_data = {
                    "question":quesiton,
                    "answer": answer,
                    "stop_reason_final": "shot_down",
                    "pred_ans": "I don't know."
                }
                    finished_texts.append(original_data)

            # assert len(query_list) == len(continued_texts), "Error in len of query_list and continued_texts"
            url_wiki = "http://0.0.0.0:"+port+"/query_kg"
            if len(query_list_kg)!=0:
                response = requests.post(url_wiki, json={"queries": query_list_kg, "k": topk})
                if response.status_code == 200:
                    result = response.json()
                    answers = result["answers"]
                    for i in range(len(answers)):
                        retrieve_docs = answers[i]
                        continued_text_now = copy.deepcopy(continued_texts_kg[i])
                        if len(retrieve_docs)>0:
                            doc_content_list = []
                            for j in range(len(retrieve_docs)):
                                doc_now = re.sub(r'^\d+\s+', '', retrieve_docs[j])
                                doc_content_list.append(f"({j+1}){doc_now}\n")
                            doc_content = ''.join(doc_content_list)

                        else:
                            doc_content = "None"
                        continued_text_now["chat_prompt"] = continued_text_now["chat_prompt"] + "</search_kg>>\n\n"+ "<searched_kg_results>\n" +  doc_content + "</searched_kg_results>\n\n"
                        continued_text_now["gen_text_store"] = continued_text_now["gen_text_store"] + "</search_kg>\n\n"+ "<searched_kg_results>\n" +  doc_content + "</searched_kg_results>\n\n"
                        continued_texts_kg[i] = continued_text_now

                else:
                    for i in range(len(continued_texts_kg)):
                        current_data = continued_texts_kg[i] 
                        original_data = {
                            "question": current_data["question"],
                            "answer": current_data["answer"],
                            "stop_reason_final": "retrieve_error",
                        }
                        continued_texts_kg[i] = copy.deepcopy(original_data)
                    # raise Exception("Error in response: the status code is not 200!")


            # assert len(query_list) == len(continued_texts), "Error in len of query_list and continued_texts"
            url_wiki = "http://0.0.0.0:"+port+"/query_case"
            if len(query_list_case)!=0:
                response = requests.post(url_wiki, json={"queries": query_list_case, "k": topk})
                if response.status_code == 200:
                    result = response.json()
                    answers = result["answers"]
                    for i in range(len(answers)):
                        retrieve_docs = answers[i]
                        continued_text_now = copy.deepcopy(continued_texts_case[i])
                        if len(retrieve_docs)>0:
                            doc_content_list = []
                            for j in range(len(retrieve_docs)):
                                doc_now = re.sub(r'^\d+\s+', '', retrieve_docs[j])
                                doc_content_list.append(f"({j+1}){doc_now}\n")
                            doc_content = ''.join(doc_content_list)

                        else:
                            doc_content = "None"
                        continued_text_now["chat_prompt"] = continued_text_now["chat_prompt"] + "</search_case>\n\n"+ "<searched_case_results> \n" +  doc_content + "</searched_case_results> \n\n"
                        continued_text_now["gen_text_store"] = continued_text_now["gen_text_store"] + "</search_case>\n\n"+ "<searched_case_results> >\n" +  doc_content + "</searched_case_results> \n\n"
                        continued_texts_case[i] = continued_text_now

                else:
                    for i in range(len(continued_texts_case)):
                        current_data = continued_texts_case[i] 
                        original_data = {
                            "question": current_data["question"],
                            "answer": current_data["answer"],
                            "stop_reason_final": "retrieve_error",
                        }
                        continued_texts_case[i] = copy.deepcopy(original_data)
                    # raise Exception("Error in response: the status code is not 200!")

            finished_all_list.extend(finished_texts)
            continued_texts = [*continued_texts_kg, *continued_texts_case]
            if len(continued_texts)==0:
                if len(finished_texts)>0:
                    with open(args.src_file.replace(".jsonl","-"+model_path.split("/")[-2]+model_path.split("/")[-1]+f"_base_temp{args.temp}_type{type}.jsonl"), "a") as f:
                        for text in finished_texts:
                            f.write(json.dumps(text) + "\n")

                break
            else:
                data_keys_again = continued_texts[0].keys()
                ds = Dataset.from_dict({key: [d[key] for d in continued_texts] for key in data_keys_again})
                continued_answer = copy.deepcopy(continued_texts)
            print("=="*80)
            print("Epoch: ",k,"New_Finished: ",len(finished_texts),"All_Finished ",len(finished_all_list),"Continued: ",len(continued_texts))

            print("Begin Writing Epoch: ",k)

            # print(continued_texts)
            print("=="*80)
            # print(finished_texts)
            if len(finished_texts)>0:
                with open(args.src_file.replace(".jsonl","-"+model_path.split("/")[-2]+model_path.split("/")[-1]+f"_base_temp{args.temp}_type{type}.jsonl"), "a") as f:
                    for text in finished_texts:
                        f.write(json.dumps(text) + "\n")

    if dist.is_initialized():
            dist.destroy_process_group()
if __name__ == "__main__":
    # mp.set_start_method("spawn", force=True)
    main()