include { generate_safetensors } from './modules/generate_safetensors.nf'
include { verify_safetensors } from './modules/verify_safetensors.nf'
include { pool_embeddings } from './modules/pool_embeddings.nf'

workflow {
    seq_file = file(params.sequence)

    // Thanks for the regex Claude
    if (seq_file.name ==~ /.*(?i)\.(fastq|fq)(\.gz)?$/) {
        seq_chunks = Channel.fromPath(params.sequence)
            .splitFastq(by: params.chunksize, file: true)

    } else if (seq_file.name ==~ /.*(?i)\.(fasta|fa|fna)(\.gz)?$/) {
        seq_chunks = Channel.fromPath(params.sequence)
            .splitFasta(by: params.chunksize, file: true)

    } else {
        error "Unsupported file format: ${seq_file.name}. Please provide a FASTA (.fa, .fasta) or FASTQ (.fq, .fastq) file."
    }

    gen_out = generate_safetensors(seq_chunks)
    all_chunks = gen_out.chunk_safetensors.collect()

    verify_safetensors(all_chunks)

    if (params.pool) {
        pool_embeddings(all_chunks)
    }
}
