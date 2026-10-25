from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
text_splitter = RecursiveCharacterTextSplitter(chunk_size=10, chunk_overlap=5)
loader = TextLoader("speech.txt")
docs = loader.load()
split_documents = text_splitter.split_documents(docs)
print(split_documents)
