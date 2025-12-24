poetry run python -m datasets -s 1 -i datasets/inputs/nodes=100.json -o central\;nodes=100 -rp central >> create_datasets.log && \
poetry run python -m datasets -s 1 -i datasets/inputs/nodes=196.json -o central\;nodes=196 -rp central >> create_datasets.log && \
poetry run python -m datasets -s 1 -i datasets/inputs/nodes=100.json -o community12p\;nodes=100 -rp community -c 3 >> create_datasets.log && \
poetry run python -m datasets -s 1 -i datasets/inputs/nodes=196.json -o community12p\;nodes=196 -rp community -c 6 >> create_datasets.log && \
poetry run python -m datasets -s 1 -i datasets/inputs/nodes=100.json -o community25p\;nodes=100 -rp community -c 6 >> create_datasets.log && \
poetry run python -m datasets -s 1 -i datasets/inputs/nodes=196.json -o community25p\;nodes=196 -rp community -c 12 >> create_datasets.log && \
poetry run python -m datasets -s 1 -i datasets/inputs/nodes=100.json -o p2p\;nodes=100 -rp p2p >> create_datasets.log && \
poetry run python -m datasets -s 1 -i datasets/inputs/nodes=196.json -o p2p\;nodes=196 -rp p2p >> create_datasets.log
