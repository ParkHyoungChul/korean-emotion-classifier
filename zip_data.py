import shutil
import os

def zip_data_folder():
    source_dir = 'data'
    output_filename = 'data.zip'
    
    if not os.path.exists(source_dir):
        print(f"❌ '{source_dir}' 폴더를 찾을 수 없습니다.")
        return

    print(f"📦 '{source_dir}' 폴더를 '{output_filename}'으로 압축 중...")
    shutil.make_archive('data', 'zip', source_dir)
    print(f"✅ 압축 완료: {os.path.abspath(output_filename)}")
    print("🚀 이제 이 파일을 Google Colab에 업로드하세요!")

if __name__ == "__main__":
    zip_data_folder()
