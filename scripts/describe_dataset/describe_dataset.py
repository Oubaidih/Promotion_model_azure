import argparse
import pandas as pd

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-path", dest="input_path", required=True)
    parser.add_argument("--output-dataset", dest="output_dataset", required=True)

    return parser.parse_args()

if __name__ == "__main__":

    args = parse_args()

    # get data from run context
    df = pd.read_csv(args.input_path)
    print(f"the shape of data read is ({df.shape[0]} row, {df.shape[1]} columns)")
    print("Data overview : ")
    print(df.head())

    print("Summary Statistics: ")
    print(df.describe())

    print(f"Data saved in : {args.output_dataset}")
    df.to_csv(args.output_dataset, index=False)
