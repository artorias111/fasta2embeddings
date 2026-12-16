process pool_embeddings {
    label 'cpu_process'
    publishDir "${file(params.sequence).baseName}.safetensors", mode: 'copy'

    input:
    path all_chunks

    output:
    path "pooled.safetensors"

    script:
    """
    python ${projectDir}/bin/pool_embeddings.py \\
        --safetensor ${all_chunks} \\
        --skip ${params.pool_skip} \\
        --output pooled.safetensors
    """
}
