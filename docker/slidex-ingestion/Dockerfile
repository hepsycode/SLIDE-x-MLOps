# Custom SLIDE-x Ingestion with Papermill
FROM hepsycode/slide-x:1.0

# Install papermill, jupyter, and scientific dependencies for notebook execution
RUN pip3 install --no-cache-dir \
    papermill \
    jupyter \
    ipykernel \
    pandas \
    numpy \
    matplotlib \
    seaborn \
    scikit-learn

# Set working directory
WORKDIR /root/SLIDE-x

CMD ["tail", "-f", "/dev/null"]
