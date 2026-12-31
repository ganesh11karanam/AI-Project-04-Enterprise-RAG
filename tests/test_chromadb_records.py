import chromadb

# Connect to the existing persistent database
client = chromadb.PersistentClient(
    path="./vector_store"
)

# Access our enterprise document collection
collection = client.get_collection(
    name="enterprise_documents"
)

# Retrieve all stored records
results = collection.get(
    include=["documents", "metadatas", "embeddings"]
)

print("\n" + "=" * 70)
print("CHROMADB DOCUMENT VERIFICATION")
print("=" * 70)

print("\nTOTAL RECORDS:", len(results["ids"]))

for index, document_id in enumerate(results["ids"]):

    print("\n" + "-" * 70)
    print("RECORD:", index + 1)

    print("ID:", document_id)

    print("SOURCE:", results["metadatas"][index]["source"])

    print("CHUNK NUMBER:",
          results["metadatas"][index]["chunk_number"])

    print("FILE TYPE:",
          results["metadatas"][index]["file_type"])

    print("DOCUMENT TEXT:")
    print(results["documents"][index])

    print("VECTOR DIMENSIONS:",
          len(results["embeddings"][index]))

print("\n" + "=" * 70)
print("VERIFICATION COMPLETED")
print("=" * 70)

assert len(results["ids"]) == 5
assert len(set(results["ids"])) == 5

print("\nVALIDATION: PASSED")