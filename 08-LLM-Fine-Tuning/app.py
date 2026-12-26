
from pathlib import Path

import streamlit as st

from src.fine_tuning_application import FineTuningApplication


st.set_page_config(
    page_title="LLM Fine-Tuning Studio",
    page_icon="🧠",
    layout="wide"
)


def get_application():
    if "fine_tuning_app" not in st.session_state:
        st.session_state.fine_tuning_app = FineTuningApplication()

    return st.session_state.fine_tuning_app


app = get_application()

st.title("🧠 LLM Fine-Tuning Studio")
st.caption(
    "Fine-tune pretrained language models using Parameter-Efficient "
    "Fine-Tuning (LoRA)."
)

st.sidebar.header("Model Configuration")

model_name = st.sidebar.text_input(
    "Base model",
    value="distilgpt2"
)

device = st.sidebar.selectbox(
    "Device",
    ["auto", "cpu", "cuda"]
)

st.sidebar.divider()

st.sidebar.header("Dataset Configuration")

validation_ratio = st.sidebar.slider(
    "Validation split",
    min_value=0.1,
    max_value=0.4,
    value=0.2,
    step=0.05
)

max_length = st.sidebar.select_slider(
    "Maximum token length",
    options=[128, 256, 512, 1024],
    value=512
)

tokenization_batch_size = st.sidebar.selectbox(
    "Tokenization batch size",
    [4, 8, 16, 32],
    index=2
)

tab_dataset, tab_training, tab_evaluation, tab_inference = st.tabs(
    [
        "Dataset",
        "Fine-Tuning",
        "Evaluation",
        "Inference"
    ]
)


with tab_dataset:
    st.header("1. Upload and prepare dataset")

    uploaded_file = st.file_uploader(
        "Upload a training dataset",
        type=["jsonl", "csv"]
    )

    if uploaded_file is not None:
        st.success(f"Selected: {uploaded_file.name}")

        if st.button("Prepare Dataset", type="primary"):
            try:
                datasets_dir = Path("datasets")
                datasets_dir.mkdir(parents=True, exist_ok=True)

                file_path = datasets_dir / Path(
                    uploaded_file.name
                ).name

                file_path.write_bytes(uploaded_file.getvalue())

                with st.spinner("Preparing and tokenizing dataset..."):
                    result = app.prepare_dataset(
                        file_path=str(file_path),
                        validation_ratio=validation_ratio,
                        max_length=max_length,
                        batch_size=tokenization_batch_size,
                        model_name=model_name
                    )

                st.session_state.dataset_ready = True

                st.success("Dataset prepared successfully!")

                col1, col2, col3 = st.columns(3)

                col1.metric("Total records", result["total_records"])
                col2.metric(
                    "Training records",
                    result["training_records"]
                )
                col3.metric(
                    "Validation records",
                    result["evaluation_records"]
                )

                st.json(result)

            except Exception as error:
                st.error(f"Dataset preparation failed: {error}")

    if st.session_state.get("dataset_ready", False):
        st.success("Dataset is ready for fine-tuning.")

        with st.expander("View prepared dataset"):
            st.write(
                app.training_records[:5]
            )


with tab_training:
    st.header("2. Configure and train the model")

    st.subheader("LoRA configuration")

    col1, col2, col3 = st.columns(3)

    with col1:
        lora_rank = st.selectbox(
            "LoRA rank",
            [4, 8, 16, 32],
            index=1
        )

    with col2:
        lora_alpha = st.selectbox(
            "LoRA alpha",
            [8, 16, 32, 64],
            index=1
        )

    with col3:
        lora_dropout = st.slider(
            "LoRA dropout",
            0.0,
            0.5,
            0.1,
            0.05
        )

    st.subheader("Training configuration")

    col1, col2 = st.columns(2)

    with col1:
        epochs = st.number_input(
            "Training epochs",
            min_value=1,
            max_value=10,
            value=3
        )

        train_batch_size = st.selectbox(
            "Training batch size",
            [1, 2, 4, 8],
            index=1
        )

        learning_rate = st.number_input(
            "Learning rate",
            min_value=0.000001,
            max_value=0.01,
            value=0.00002,
            format="%.6f"
        )

    with col2:
        gradient_accumulation = st.selectbox(
            "Gradient accumulation steps",
            [1, 2, 4, 8],
            index=2
        )

        weight_decay = st.number_input(
            "Weight decay",
            min_value=0.0,
            max_value=1.0,
            value=0.01
        )

        warmup_steps = st.number_input(
            "Warmup steps",
            min_value=0,
            max_value=1000,
            value=0
        )

    output_dir = st.text_input(
        "Output directory",
        value="outputs/fine-tuned-model"
    )

    if st.button("Load Base Model"):
        try:
            with st.spinner("Loading pretrained model..."):
                model_info = app.load_base_model(
                    model_name=model_name,
                    device=device
                )

            st.session_state.model_ready = True
            st.success("Base model loaded successfully.")
            st.json(model_info)

        except Exception as error:
            st.error(f"Model loading failed: {error}")

    if st.button("Evaluate Base Model"):
        try:
            if not st.session_state.get("model_ready", False):
                st.error("Load the base model first.")
            elif not st.session_state.get("dataset_ready", False):
                st.error("Prepare the dataset first.")
            else:
                with st.spinner("Evaluating base model..."):
                    metrics = app.evaluate_base_model()

                st.session_state.base_evaluated = True
                st.success("Base model evaluation completed.")
                st.json(metrics)

        except Exception as error:
            st.error(f"Base evaluation failed: {error}")

    st.divider()

    if st.button("Start LoRA Fine-Tuning", type="primary"):
        try:
            if not st.session_state.get("model_ready", False):
                st.error("Load the base model first.")
            elif not st.session_state.get("dataset_ready", False):
                st.error("Prepare the dataset first.")
            elif not st.session_state.get("base_evaluated", False):
                st.error("Evaluate the base model first.")
            else:
                training_parameters = {
                    "num_train_epochs": int(epochs),
                    "per_device_train_batch_size": int(train_batch_size),
                    "per_device_eval_batch_size": int(train_batch_size),
                    "gradient_accumulation_steps": int(
                        gradient_accumulation
                    ),
                    "learning_rate": float(learning_rate),
                    "weight_decay": float(weight_decay),
                    "warmup_steps": int(warmup_steps)
                }

                lora_parameters = {
                    "rank": int(lora_rank),
                    "alpha": int(lora_alpha),
                    "dropout": float(lora_dropout)
                }

                progress = st.progress(0)
                status = st.empty()

                status.info("Fine-tuning is running...")

                with st.spinner("Training the LoRA adapter..."):
                    result = app.train(
                        training_parameters=training_parameters,
                        lora_parameters=lora_parameters,
                        output_dir=output_dir
                    )

                progress.progress(100)
                status.success("Fine-tuning completed!")

                st.session_state.training_complete = True

                st.subheader("Fine-tuning results")
                st.json(result)

        except Exception as error:
            st.error(f"Fine-tuning failed: {error}")


with tab_evaluation:
    st.header("3. Evaluate and compare models")

    if st.button("Compare Base and Fine-Tuned Models"):
        try:
            if not st.session_state.get("training_complete", False):
                st.error("Complete fine-tuning before comparison.")
            else:
                comparison_path = (
                    Path(output_dir) / "comparison.json"
                )

                result = app.compare_models(
                    output_path=str(comparison_path)
                )

                st.session_state.comparison_complete = True

                st.success("Model comparison completed.")

                st.subheader("Performance verdict")
                st.write(result["verdict"])

                col1, col2 = st.columns(2)

                improvements = result["improvements"]

                col1.metric(
                    "Loss improvement",
                    f'{improvements["loss_improvement_percent"]}%'
                    if improvements["loss_improvement_percent"] is not None
                    else "N/A"
                )

                col2.metric(
                    "Perplexity improvement",
                    f'{improvements["perplexity_improvement_percent"]}%'
                    if improvements["perplexity_improvement_percent"] is not None
                    else "N/A"
                )

                st.subheader("Complete comparison")
                st.json(result)

        except Exception as error:
            st.error(f"Comparison failed: {error}")

    if st.session_state.get("comparison_complete", False):
        st.success("Comparison report is available in the output directory.")


with tab_inference:
    st.header("4. Generate text")

    st.write(
        "Use your fine-tuned model to generate text from a prompt."
    )

    prompt = st.text_area(
        "Enter your prompt",
        placeholder="Explain machine learning in simple terms..."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        max_new_tokens = st.slider(
            "Maximum new tokens",
            20,
            300,
            100
        )

    with col2:
        temperature = st.slider(
            "Temperature",
            0.1,
            1.5,
            0.7,
            0.1
        )

    with col3:
        top_p = st.slider(
            "Top-p",
            0.1,
            1.0,
            0.9,
            0.05
        )

    if st.button("Generate Response", type="primary"):
        try:
            if not st.session_state.get("training_complete", False):
                st.error("Fine-tune the model before generating text.")
            elif not prompt.strip():
                st.warning("Enter a prompt first.")
            else:
                with st.spinner("Generating response..."):
                    response = app.generate(
                        prompt=prompt,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p
                    )

                st.subheader("Generated response")
                st.write(response)

        except Exception as error:
            st.error(f"Generation failed: {error}")


st.divider()

st.caption(
    "LLM Fine-Tuning Studio | Project 8 | LoRA-based fine-tuning"
)
