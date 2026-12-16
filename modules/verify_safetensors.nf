process verify_safetensors {
    label 'cpu_process'
    publishDir "${file(params.sequence).baseName}.safetensors", mode: 'copy'

    input:
    path all_chunks

    output:
    path "safetensor.dimension_check.txt"

    script:
    """
    python ${projectDir}/bin/check_embeddings.py --safetensor ${all_chunks} > safetensor.dimension_check.txt
    """
}
