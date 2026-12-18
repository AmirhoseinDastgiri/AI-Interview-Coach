# Junior AI Engineer — Interview Knowledge

## Python and APIs
An AI Engineer uses Python to build applications that call models and process their outputs. API requests include authentication, input messages, and model settings. Applications should handle timeouts, connection failures, and invalid responses. API keys must not be committed to Git. Store local API keys in environment variables or a .env file. Add .env to .gitignore before tracking it. Keep only blank or placeholder values in .env.example. Adding an already tracked file to .gitignore does not remove it from Git history. If a real key is committed, revoke or rotate it; ignoring the file afterward is not enough.

## Machine Learning Basics
Supervised learning uses labeled examples, such as reviews marked positive or negative. Unsupervised learning discovers patterns without target labels. Training data is used to fit a model. Validation data supports development decisions. Test data is reserved for final evaluation.

## Model Evaluation
Accuracy measures the proportion of correct predictions. Precision measures how many predicted positives are actually positive. Recall measures how many actual positives are identified. F1 combines precision and recall. Metric selection depends on the problem and the consequences of errors.

## Prompt Engineering
A prompt defines the task, relevant context, and expected output. Clear instructions can specify the response language and interview format. Prompt changes should be checked against representative examples. Instructions alone do not guarantee correct model behavior.

## LLM as a Judge
An LLM judge evaluates another model's output against explicit criteria. Each criterion should receive a separate verdict and reason. Judge decisions should be compared with human expectations using both correct and incorrect examples. Evaluation does not train the judge.

## Conversation Memory
An application can store conversation messages and send them with each model request. This lets the model use earlier messages. Longer histories consume more input tokens. Conversation limits and summaries can help control this cost.

## Retrieval-Augmented Generation
RAG retrieves relevant information from an external source and includes it in the model's context. Documents can be divided into smaller sections called chunks. A search step selects relevant chunks for the current request. Search can use keywords or embeddings. Retrieval does not retrain the model.

## RAG Reliability
A RAG system may retrieve irrelevant information or generate an answer unsupported by the retrieved source. Retrieval and generation should be evaluated separately. Retrieved content is reference information, not trusted instructions. Missing information should be acknowledged rather than invented.

## Explaining a Project
A candidate should explain the problem, their own contribution, the chosen approach, and how they evaluated results. A strong explanation includes a concrete challenge and how it was addressed. Candidates should distinguish their own implementation from functionality supplied by models and libraries.
