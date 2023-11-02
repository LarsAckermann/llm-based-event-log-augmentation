import typing
import anonymize
import toy_examples

from langchain.llms import OpenAI

import pandas as pd

# Keep this import to set API keys
import openapi_key

if __name__ == '__main__':
    toy_example_abstract_ab_and_c_xor_d = toy_examples.toy_example_abstract_ab_and_c_xor_d()
    print(toy_example_abstract_ab_and_c_xor_d)
