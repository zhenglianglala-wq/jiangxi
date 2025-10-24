import pandas as pd
import os

def process_recovery_data(input_file_path):
    """
    读取一个表格文件，根据“修复模式”列的值将其拆分为“自然恢复”和“工程恢复”两个文件。

    参数:
    input_file_path (str): 输入文件（CSV或Excel）的路径。
    """
    # --- 1. 定义常量 ---
    # 您可以根据实际情况修改这些值
    COLUMN_TO_CHECK = '修复模式'
    VALUE_NATURAL = '自然恢复'
    VALUE_ENGINEERED = '工程修复'


    # --- 2. 检查输入文件是否存在 ---
    if not os.path.exists(input_file_path):
        print(f"错误：找不到文件 '{input_file_path}'。请检查文件路径是否正确。")
        return

    # --- 3. 读取表格数据 ---
    try:
        # 根据文件扩展名选择合适的读取函数
        if input_file_path.endswith('.csv'):
            df = pd.read_csv(input_file_path)
        elif input_file_path.endswith('.xlsx'):
            df = pd.read_excel(input_file_path)
        else:
            print(f"错误：不支持的文件格式。请输入 .csv 或 .xlsx 文件。")
            return
        
        print(f"成功读取文件: {input_file_path}")
        print(f"表格共有 {len(df)} 行数据。")

    except Exception as e:
        print(f"读取文件时出错: {e}")
        return

    # --- 4. 检查“修复模式”列是否存在 ---
    if COLUMN_TO_CHECK not in df.columns:
        print(f"错误：在表格中找不到名为 '{COLUMN_TO_CHECK}' 的列。")
        print(f"可用的列有: {list(df.columns)}")
        return

    # --- 5. 筛选数据 ---
    # 筛选出“修复模式”为“自然恢复”的所有行
    natural_recovery_df = df[df[COLUMN_TO_CHECK] == VALUE_NATURAL].copy()

    # 筛选出“修复模式”为“工程恢复”的所有行
    engineered_recovery_df = df[df[COLUMN_TO_CHECK] == VALUE_ENGINEERED].copy()

    print(f"找到 {len(natural_recovery_df)} 条 '{VALUE_NATURAL}' 数据。")
    print(f"找到 {len(engineered_recovery_df)} 条 '{VALUE_ENGINEERED}' 数据。")

    # --- 6. 定义输出文件名并保存 ---
    # 获取原始文件名（不含扩展名）作为输出文件的前缀
    base_name = os.path.splitext(os.path.basename(input_file_path))[0]
    output_natural_file = f"{base_name}_自然恢复.xlsx"
    output_engineered_file = f"{base_name}_工程恢复.xlsx"

    try:
        # 保存为 Excel 文件
        # index=False 表示不将 DataFrame 的索引写入文件
        # encoding='utf_8_sig' 确保中文在 Excel 中打开时不会乱码
        natural_recovery_df.to_excel(output_natural_file, index=False, engine='openpyxl')
        engineered_recovery_df.to_excel(output_engineered_file, index=False, engine='openpyxl')

        print("-" * 30)
        print("处理完成！")
        print(f"自然恢复数据已保存至: {output_natural_file}")
        print(f"工程恢复数据已保存至: {output_engineered_file}")

    except Exception as e:
        print(f"保存文件时出错: {e}")

# --- 主程序入口 ---
if __name__ == "__main__":
    # ##############################################
    # #  请在这里修改您的输入文件名              #
    # ##############################################
    input_file = "excel_deal/allpoint_batch_analysis.xlsx"  # <-- 例如: "生态数据表.csv" 或 "修复项目清单.xlsx"
    
    process_recovery_data(input_file)