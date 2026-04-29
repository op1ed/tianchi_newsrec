import multitasking
import pandas as pd

arr = [0, 1, 8]
df_temp = pd.DataFrame(
    {
        "article_id": arr,
    }
)

print(type(df_temp["article_id"]))