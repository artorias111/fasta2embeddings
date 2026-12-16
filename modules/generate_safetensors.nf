process generate_safetensors {
    label 'gpu_process'
    publishDir "${file(params.sequence).baseName}.safetensors", mode: 'copy'

    input:
    path sequences

    output:
    path "*_chunk.*.safetensors", emit: chunk_safetensors

    script:
    """
    easyevo2 embed ${sequences} \\
        --output "${sequences.baseName}_chunk.safetensors" \\
        --merge
    """
}
