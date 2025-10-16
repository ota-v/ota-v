docker run -it \
    -v "./:/ota-v" \
    -v "${HOME_DIR}/.ogbench:/root/.ogbench" \
    -w /ota-v \
    --gpus all \
    "${IMAGE_NAME}:1.1.5" \
    bash -c "wandb login ${WANDB_API_KEY} && bash"
