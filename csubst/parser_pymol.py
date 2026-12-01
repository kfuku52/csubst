import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pymol

from io import StringIO
import copy
import os
import re
import subprocess

from csubst import sequence
from csubst import output_safety
from csubst import sequence_io
from csubst import resource_cache
from csubst import runtime
from csubst import structure_coordinates
from csubst import structure_resources
from csubst import utility
from csubst import ete

def _cmd_delete_all():
    delete = getattr(pymol.cmd, 'delete', None)
    if callable(delete):
        return delete('all')
    return pymol.cmd.do('delete all')


def _cmd_load(path, object_name=None):
    load = getattr(pymol.cmd, 'load', None)
    if callable(load):
        if object_name is None:
            return load(path)
        return load(path, object=str(object_name))
    if object_name is None:
        return pymol.cmd.do('load {}'.format(path))
    return pymol.cmd.do('load {}, {}'.format(path, object_name))


def _cmd_remove(selection):
    remove = getattr(pymol.cmd, 'remove', None)
    if callable(remove):
        return remove(selection)
    return pymol.cmd.do('remove {}'.format(selection))


def _cmd_hide(representation, selection='all'):
    hide = getattr(pymol.cmd, 'hide', None)
    if callable(hide):
        return hide(representation, selection)
    return pymol.cmd.do('hide {}'.format(representation))


def _cmd_show(representation, selection='all'):
    show = getattr(pymol.cmd, 'show', None)
    if callable(show):
        return show(representation, selection)
    return pymol.cmd.do('show {}'.format(representation))


def _cmd_set(setting_name, value, selection=''):
    set_cmd = getattr(pymol.cmd, 'set', None)
    if callable(set_cmd):
        return set_cmd(setting_name, value, selection)
    if selection != '':
        return pymol.cmd.do('set {}, {}, {}'.format(setting_name, value, selection))
    return pymol.cmd.do('set {}, {}'.format(setting_name, value))


def _cmd_color(color_name, selection):
    color = getattr(pymol.cmd, 'color', None)
    if callable(color):
        return color(color_name, selection)
    return pymol.cmd.do('color {}, {}'.format(color_name, selection))


def _cmd_count_atoms(selection):
    count_atoms = getattr(pymol.cmd, 'count_atoms', None)
    if callable(count_atoms):
        return int(count_atoms(selection))
    return 0


def _cmd_zoom(selection='all'):
    zoom = getattr(pymol.cmd, 'zoom', None)
    if callable(zoom):
        return zoom(selection)
    return pymol.cmd.do('zoom')


def _cmd_select(name, selection):
    select = getattr(pymol.cmd, 'select', None)
    if callable(select):
        return select(str(name), str(selection))
    return pymol.cmd.do('select {}, {}'.format(name, selection))


def _cmd_preset_ligand_sites_trans_hq(selection='all'):
    preset_module = getattr(pymol, 'preset', None)
    preset_func = getattr(preset_module, 'ligand_sites_trans_hq', None)
    if callable(preset_func):
        return preset_func(selection=selection)
    return pymol.cmd.do("preset.ligand_sites_trans_hq(selection='{}')".format(selection))


def _cmd_color_organic():
    util_module = getattr(pymol, 'util', None)
    cbag = getattr(util_module, 'cbag', None)
    if callable(cbag):
        return cbag('organic')
    return pymol.cmd.do('util.cbag organic')


def _has_organic_ligand():
    return (_cmd_count_atoms('organic') > 0)


def initialize_pymol(pdb_id, g=None):
    #pymol.pymol_argv = ['pymol','-qc']
    #pymol.finish_launching()
    _cmd_delete_all()
    pdb_id = str(pdb_id)
    is_old_pdb_code = bool(re.fullmatch('[0-9][A-Za-z0-9]{3}', pdb_id))
    is_new_pdb_code = bool(re.fullmatch('pdb_[0-9]{5}[A-Za-z0-9]{3}', pdb_id, flags=re.IGNORECASE))
    if is_old_pdb_code|is_new_pdb_code:
        g = {} if g is None else g
        structure_path = structure_resources.ensure_rcsb_structure(
            pdb_id=pdb_id,
            cache_dir=g.get('resource_cache_dir', ''),
            network_timeout=float(g.get('database_timeout', 30.0)),
            poll_seconds=float(
                g.get('resource_lock_poll', resource_cache.DEFAULT_LOCK_POLL_SECONDS)
            ),
            lock_timeout_seconds=float(
                g.get('resource_lock_timeout', resource_cache.DEFAULT_LOCK_TIMEOUT_SECONDS)
            ),
        )
        print('Loading cached RCSB structure {}: {}'.format(pdb_id, structure_path), flush=True)
        _cmd_load(structure_path, object_name=pdb_id)
    else:
        print('Loading PDB file: {}'.format(pdb_id), flush=True)
        _cmd_load(pdb_id)


def get_structure_tip_aa_alignment(g):
    alignment_path = str(g.get('alignment_file', '')).strip()
    if alignment_path == '':
        return None
    alignment_path_abs = os.path.abspath(alignment_path)
    cached = g.get('_structure_tip_aa_alignment', None)
    if isinstance(cached, dict) and cached.get('alignment_path', None) == alignment_path_abs:
        return cached.get('sequences', None)
    aa_by_tip = sequence.build_tip_aa_alignment_from_codon_alignment(
        g=g,
        alignment_path=alignment_path,
    )
    g['_structure_tip_aa_alignment'] = {
        'alignment_path': alignment_path_abs,
        'sequences': aa_by_tip,
    }
    if not bool(g.get('_structure_tip_aa_alignment_reported', False)):
        aligned_sites = len(next(iter(aa_by_tip.values()))) if len(aa_by_tip) > 0 else 0
        print(
            'Using input codon alignment for full-length structure search/mapping: {} '
            '({:,} aligned amino-acid sites).'.format(alignment_path_abs, aligned_sites),
            flush=True,
        )
        g['_structure_tip_aa_alignment_reported'] = True
    return aa_by_tip


def write_structure_tip_aa_alignment(outfile, g):
    aa_by_tip = get_structure_tip_aa_alignment(g=g)
    if aa_by_tip is None:
        return False
    lines = list()
    for name, aligned_sequence in aa_by_tip.items():
        lines.append('>' + str(name))
        lines.append(str(aligned_sequence))
    with open(outfile, 'w') as handle:
        if len(lines) > 0:
            handle.write('\n'.join(lines) + '\n')
    print('Writing full-length tip AA alignment:', outfile, flush=True)
    return True

def write_mafft_alignment(g):
    tmp_pdb_fasta = runtime.temp_path('tmp.csubst.pdb_seq.fa')
    mafft_workdir = os.path.dirname(os.path.abspath(tmp_pdb_fasta)) or os.getcwd()
    mafft_map_file = tmp_pdb_fasta+'.map'
    if os.path.exists(mafft_map_file):
        os.remove(mafft_map_file)
    pdb_seq = pymol.cmd.get_fastastr(selection='polymer.protein', state=-1, quiet=1)
    with open(tmp_pdb_fasta, 'w') as f:
        f.write(pdb_seq)
    leaf_aa_fasta = runtime.temp_path('tmp.csubst.leaf.aa.fa')
    wrote_input_alignment = write_structure_tip_aa_alignment(outfile=leaf_aa_fasta, g=g)
    if not wrote_input_alignment:
        sequence.write_alignment(outfile=leaf_aa_fasta, mode='aa', g=g, leaf_only=True)
    cmd_mafft = [g['mafft_exe'], '--keeplength', '--mapout', '--quiet',
                 '--thread', str(g['threads']),]
    if g['mafft_op'] >= 0:
        cmd_mafft += ['--op', str(g['mafft_op']),]
    if g['mafft_ep'] >= 0:
        cmd_mafft += ['--ep', str(g['mafft_ep']),]
    cmd_mafft += ['--add', os.path.basename(tmp_pdb_fasta), os.path.basename(leaf_aa_fasta)]
    print('Running MAFFT to align the PDB sequence with the input alignment.', flush=True)
    print('Command: {}'.format(' '.join(cmd_mafft)), flush=True)
    try:
        out_mafft = subprocess.run(cmd_mafft, cwd=mafft_workdir, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError as exc:
        raise AssertionError('mafft PATH cannot be found: {}'.format(g['mafft_exe'])) from exc
    if out_mafft.returncode != 0:
        stderr_text = out_mafft.stderr.decode('utf8', errors='replace').strip()
        if stderr_text == '':
            stderr_text = 'unknown error'
        txt = 'MAFFT failed with exit code {}: {}'
        raise RuntimeError(txt.format(out_mafft.returncode, stderr_text))
    if not out_mafft.stdout:
        txt = 'File size of {} is 0. A wrong ID might be specified in --pdb.'
        raise ValueError(txt.format(g['mafft_add_fasta']))
    if not os.path.isfile(mafft_map_file):
        raise RuntimeError('MAFFT map output file was not generated: {}'.format(mafft_map_file))
    output_safety.validate_destination(g['mafft_add_fasta'])
    with open(g['mafft_add_fasta'], 'w') as f:
        f.write(out_mafft.stdout.decode('utf8'))
    print('MAFFT alignment file was generated: {}'.format(g['mafft_add_fasta']), flush=True)
    print(
        "Since CSUBST does not automatically exclude poorly aligned regions, "
        "please carefully check the MAFFT alignment file before interpreting substitution events.",
        flush=True
    )
    print(
        "If manual adjustments are necessary, please correct the amino acid positions of the "
        "database-derived sequences and use the updated MAFFT alignment file as input with --user_alignment.",
        flush=True
    )
    print(
        "When manually editing the alignment, do not disturb the amino acid positions. "
        "If excess amino acid sites are present in the database-derived sequences, remove them, "
        "but be mindful of amino acid site numbering because CSUBST cannot account for numbering shifts "
        "introduced by manual removal.",
        flush=True
    )
    print(
        "If you choose to rerun CSUBST with --user_alignment, please use the same --alignment_file "
        "that was used in this run.",
        flush=True
    )
    print('', flush=True)

def get_residue_numberings():
    # Use the same guide atoms and ordering as get_fastastr(polymer.protein).
    residues = {}
    pymol.cmd.iterate(
        'polymer.protein & guide & alt +A',
        'residues.setdefault((model, chain), []).append(resi)',
        space={'residues': residues},
    )
    out = {}
    for (object_name, chain), labels in residues.items():
        if object_name.endswith('_pol_conts'):
            continue
        key = object_name + '_' + chain
        # The integer output uses 0 for unmapped residues. An insertion-coded
        # residue still occupies a sequence position before the next number.
        out[key] = pd.DataFrame({
            'pdb_residue_label_' + key: labels,
            'codon_site_' + key: np.arange(1, len(labels) + 1),
            'codon_site_pdb_' + key: [int(x) if re.fullmatch(r'[+-]?[0-9]+', x) else 0 for x in labels],
        })
    return out

def add_pdb_residue_numbering(df):
    for key, numbering in get_residue_numberings().items():
        site_col = 'codon_site_' + key
        if site_col in df and not numbering.empty:
            df = df.merge(numbering, on=site_col, how='left')
            df['codon_site_pdb_' + key] = df['codon_site_pdb_' + key].fillna(0).astype(int)
            df['pdb_residue_label_' + key] = df['pdb_residue_label_' + key].fillna('')
    print('The column "codon_site_**ID**" indicates the positions of codons/amino acids in the sequence "**ID**" in the input alignment. 0 = missing site.')
    print('The column "codon_site_pdb_**ID**" indicates the positions of codons/amino acids in the sequence "**ID**" in the PDB file. 0 = missing site.')
    print('pdb_residue_label_**ID** preserves the PDB author number and insertion code. An empty field indicates an unmapped site.')
    return df


def _get_chain_ca_coordinates():
    out = dict()
    object_names = [on for on in pymol.cmd.get_names() if not str(on).endswith('_pol_conts')]
    for object_name in object_names:
        for ch in pymol.cmd.get_chains(object_name):
            key = object_name + '_' + ch
            model = pymol.cmd.get_model('{} and chain {} and polymer.protein and name CA and alt +A'.format(object_name, ch or '""'))
            residue_coord = dict()
            for atom in model.atom:
                residue_coord.setdefault(atom.resi, np.asarray(atom.coord, dtype=np.float64))
            out[key] = residue_coord
    return out


def add_contact_degree_from_structure(df, distance_cutoff=8.0, chain_col=None):
    distance_cutoff = float(distance_cutoff)
    if distance_cutoff <= 0:
        raise ValueError('distance_cutoff should be > 0.')
    out = df.copy(deep=True)
    chain_name = structure_coordinates.best_chain(out) if chain_col is None else chain_col.removeprefix('codon_site_pdb_')
    if chain_name is None:
        out.loc[:, 'epistasis_contact_chain'] = ''
        out.loc[:, 'epistasis_contact_residue'] = 0
        out.loc[:, 'epistasis_contact_residue_label'] = ''
        out.loc[:, 'epistasis_contact_degree'] = np.nan
        out.loc[:, 'epistasis_contact_degree_z'] = 0.0
        out.loc[:, 'epistasis_contact_proximity'] = np.nan
        out.loc[:, 'epistasis_contact_proximity_z'] = 0.0
        return out
    labels = structure_coordinates.residue_labels(out, chain_name)
    chain_coord = _get_chain_ca_coordinates().get(chain_name, {})
    mapped_residues = sorted(set(labels) & chain_coord.keys())
    residue_degree = dict()
    residue_proximity = dict()
    if len(mapped_residues) > 0:
        xyz = np.array([chain_coord[resi] for resi in mapped_residues], dtype=np.float64)
        delta = xyz[:, np.newaxis, :] - xyz[np.newaxis, :, :]
        dist2 = np.einsum('ijk,ijk->ij', delta, delta)
        cutoff2 = distance_cutoff ** 2
        degree = (dist2 <= cutoff2).sum(axis=1).astype(np.int64) - 1
        dist = np.sqrt(np.clip(dist2, a_min=0.0, a_max=None))
        proximity_weight = np.clip((distance_cutoff - dist) / distance_cutoff, a_min=0.0, a_max=None)
        np.fill_diagonal(proximity_weight, 0.0)
        proximity = proximity_weight.sum(axis=1, dtype=np.float64)
        residue_degree = dict(zip(mapped_residues, degree))
        residue_proximity = dict(zip(mapped_residues, proximity))
    degree_values = labels.map(residue_degree).to_numpy(dtype=np.float64)
    proximity_values = labels.map(residue_proximity).to_numpy(dtype=np.float64)
    out.loc[:, 'epistasis_contact_chain'] = chain_name
    legacy = pd.to_numeric(out['codon_site_pdb_' + chain_name], errors='coerce').fillna(0).astype(np.int64)
    out.loc[:, 'epistasis_contact_residue'] = legacy.clip(lower=0)
    out.loc[:, 'epistasis_contact_residue_label'] = labels
    out.loc[:, 'epistasis_contact_degree'] = degree_values
    out.loc[:, 'epistasis_contact_proximity'] = proximity_values
    degree_z_values = np.zeros(shape=(out.shape[0],), dtype=np.float64)
    is_finite = np.isfinite(degree_values)
    if is_finite.any():
        finite_values = degree_values[is_finite]
        mean = finite_values.mean()
        std = finite_values.std(ddof=0)
        if std > 0:
            degree_z_values[is_finite] = (finite_values - mean) / std
        else:
            degree_z_values[is_finite] = 0.0
    out.loc[:, 'epistasis_contact_degree_z'] = degree_z_values
    proximity_z_values = np.zeros(shape=(out.shape[0],), dtype=np.float64)
    is_finite = np.isfinite(proximity_values)
    if is_finite.any():
        finite_values = proximity_values[is_finite]
        mean = finite_values.mean()
        std = finite_values.std(ddof=0)
        if std > 0:
            proximity_z_values[is_finite] = (finite_values - mean) / std
        else:
            proximity_z_values[is_finite] = 0.0
    out.loc[:, 'epistasis_contact_proximity_z'] = proximity_z_values
    return out


def add_coordinate_from_mafft_map(df, mafft_map_file='tmp.csubst.pdb_seq.fa.map'):
    mafft_map_file = runtime.temp_path(mafft_map_file)
    print('Loading amino acid coordinates from: {}'.format(mafft_map_file), flush=True)
    with open(mafft_map_file, 'r') as f:
        map_str = f.read()
    map_list = map_str.split('>')[1:]
    for map_item in map_list:
        map_lines = map_item.splitlines()
        if len(map_lines)==0:
            continue
        seq_name = map_lines[0]
        seq_csv = '\n'.join(map_lines[1:])
        if seq_csv.strip()=='': # empty data
            df.loc[:,'codon_site_'+seq_name] = 0
            df.loc[:,'aa_'+seq_name] = ''
        else:
            try:
                df_tmp = pd.read_csv(StringIO(seq_csv), comment='#', header=None)
            except pd.errors.EmptyDataError:
                df.loc[:, 'codon_site_'+seq_name] = 0
                df.loc[:, 'aa_'+seq_name] = ''
                continue
            df_tmp.columns = ['aa_'+seq_name, 'codon_site_'+seq_name, 'codon_site_alignment']
            aln_site_str = df_tmp['codon_site_alignment'].astype(str).str.strip()
            is_missing_in_aln = aln_site_str.isin(['', '-'])
            df_tmp = df_tmp.loc[~is_missing_in_aln, :].copy()
            if df_tmp.shape[0] == 0:
                df.loc[:, 'codon_site_'+seq_name] = 0
                df.loc[:, 'aa_'+seq_name] = ''
                continue
            aln_sites = pd.to_numeric(df_tmp['codon_site_alignment'], errors='coerce')
            if aln_sites.isna().any():
                invalid_values = df_tmp.loc[aln_sites.isna(), 'codon_site_alignment'].astype(str).tolist()
                invalid_txt = ','.join(invalid_values[:5])
                if len(invalid_values) > 5:
                    invalid_txt += ',...'
                txt = 'Invalid codon_site_alignment value(s) in {} for sequence {}: {}'
                raise ValueError(txt.format(mafft_map_file, seq_name, invalid_txt))
            df_tmp = df_tmp.drop(columns=['codon_site_alignment']).assign(
                codon_site_alignment=aln_sites.astype(np.int64).to_numpy(copy=False)
            )
            df = pd.merge(df, df_tmp, on='codon_site_alignment', how='left')
            codon_col = 'codon_site_' + seq_name
            aa_col = 'aa_' + seq_name
            codon_raw = df[codon_col]
            codon_text = codon_raw.astype(str).str.strip()
            is_missing_codon = codon_raw.isna() | codon_text.isin(['', '-'])
            codon_numeric = pd.to_numeric(codon_raw, errors='coerce')
            is_invalid_codon = (~is_missing_codon) & codon_numeric.isna()
            if is_invalid_codon.any():
                invalid_values = df.loc[is_invalid_codon, codon_col].astype(str).tolist()
                invalid_txt = ','.join(invalid_values[:5])
                if len(invalid_values) > 5:
                    invalid_txt += ',...'
                txt = 'Invalid codon_site value(s) in {} for sequence {}: {}'
                raise ValueError(txt.format(mafft_map_file, seq_name, invalid_txt))
            df[codon_col] = codon_numeric.fillna(0).astype(int)
            df[aa_col] = df.loc[:, aa_col].fillna('')
            df.loc[df[codon_col] == 0, aa_col] = ''
    return df

def add_coordinate_from_user_alignment(df, user_alignment, *, num_alignment_sites=None):
    print('Loading amino acid coordinates from: {}'.format(user_alignment), flush=True)
    pdb_fasta = pymol.cmd.get_fastastr(selection='polymer.protein', state=-1, quiet=1)
    pdb_seqs = sequence_io.records_to_dict(sequence_io.iter_fasta_records(StringIO(pdb_fasta)), key='id')
    user_seqs = sequence_io.records_to_dict(sequence_io.iter_fasta_records(user_alignment), key='id')
    matched = [name for name in user_seqs if name in pdb_seqs]
    if not matched:
        txt = 'No sequence name overlap was found between PDB-derived sequences ({}) and --user_alignment sequences ({}).'
        raise ValueError(txt.format(','.join(sorted(pdb_seqs)), ','.join(sorted(user_seqs))))

    if num_alignment_sites is None:
        num_alignment_sites = len(df)
    sites = (df['codon_site_alignment'].to_numpy(dtype=np.int64) - 1
             if 'codon_site_alignment' in df else np.arange(len(df)))
    if np.any((sites < 0) | (sites >= num_alignment_sites)):
        raise ValueError('Site table coordinates fall outside the input alignment.')
    for name in matched:
        aligned = user_seqs[name].upper()
        if len(aligned) != num_alignment_sites:
            txt = 'The alignment length should match between --alignment_file ({} sites) and --user_alignment ({} sites)'
            raise ValueError(txt.format(num_alignment_sites, len(aligned)))
        pdb_sequence = pdb_seqs[name].upper()
        coordinates = np.zeros(num_alignment_sites, dtype=np.int64)
        offset = 0
        for site, residue in enumerate(aligned):
            if residue == '-':
                continue
            pos = pdb_sequence.find(residue, offset)
            if pos == -1:
                txt = 'Unable to map --user_alignment residue at position {} for sequence "{}" to the PDB sequence "{}".'
                raise ValueError(txt.format(site + 1, name, name))
            offset = pos + 1
            coordinates[site] = offset
        df['aa_' + name] = [aligned[i] if coordinates[i] else '' for i in sites]
        df['codon_site_' + name] = coordinates[sites]
    return df

def calc_aa_identity(g):
    seqs = sequence.read_fasta(path=g['mafft_add_fasta'])
    seqnames = list(seqs.keys())
    pdb_base = re.sub(r'\..*', '', os.path.basename(g['pdb']))
    pdb_seqnames = [ sn for sn in seqnames if sn.startswith(pdb_base) ]
    other_seqnames = [ sn for sn in seqnames if not sn.startswith(pdb_base) ]
    aa_identity_values = dict()
    for pdb_seqname in pdb_seqnames:
        aa_identity_values[pdb_seqname] = []
        for other_seqname in other_seqnames:
            aa_identity = sequence.calc_identity(seq1=seqs[pdb_seqname], seq2=seqs[other_seqname])
            aa_identity_values[pdb_seqname].append(aa_identity)
        aa_identity_values[pdb_seqname] = np.array(aa_identity_values[pdb_seqname])
    aa_identity_means = dict()
    for pdb_seqname in pdb_seqnames:
        finite_identity = aa_identity_values[pdb_seqname][
            np.isfinite(aa_identity_values[pdb_seqname])
        ]
        if finite_identity.shape[0] == 0:
            aa_identity_means[pdb_seqname] = np.nan
        else:
            aa_identity_means[pdb_seqname] = finite_identity.mean()
    aa_ranges = dict()
    for pdb_seqname in pdb_seqnames:
        alphabet_sites = [ m.start() for m in re.finditer('[a-zA-Z]', seqs[pdb_seqname]) ]
        if len(alphabet_sites)==0:
            aa_start = 0
            aa_end = 0
        else:
            aa_start = min(alphabet_sites)
            aa_end = max(alphabet_sites)
        aa_ranges[pdb_seqname] = [aa_start, aa_end]
    g['aa_identity_values'] = aa_identity_values
    g['aa_identity_means'] = aa_identity_means
    g['aa_spans'] = aa_ranges
    return g

def mask_subunit(g):
    protein_chains = pymol.cmd.get_chains('polymer.protein')
    nucleic_chains = pymol.cmd.get_chains('polymer.nucleic')
    colors = ['wheat','slate','salmon','brightorange','violet','olive',
              'firebrick','pink','marine','density','cyan','chocolate','teal',]
    num_chains = len(protein_chains) + len(nucleic_chains)
    if num_chains > len(colors):
        colors *= int(num_chains/len(colors)) + 1 # for supercomplex
    for nucleotide in ['DG','DT','DA','DC']: # DNA
        _cmd_color('pink', 'resn ' + nucleotide)
    if len(protein_chains) == 1:
        return None
    g = calc_aa_identity(g)
    pdb_seqnames = list(g['aa_identity_means'].keys())
    if len(pdb_seqnames) == 0:
        txt = 'No sequence with PDB basename prefix was found in {}. Skipping subunit masking.'
        print(txt.format(g['mafft_add_fasta']), flush=True)
        return None
    finite_identity_items = [item for item in g['aa_identity_means'].items() if np.isfinite(item[1])]
    if len(finite_identity_items) > 0:
        max_pdb_seqname = max(finite_identity_items, key=lambda item: item[1])[0]
    else:
        max_pdb_seqname = pdb_seqnames[0]
    max_spans = g['aa_spans'][max_pdb_seqname]
    i = 0
    for pdb_seqname in pdb_seqnames:
        if pdb_seqname==max_pdb_seqname:
            continue
        spans = g['aa_spans'][pdb_seqname]
        is_nonoverlapping_N_side = (max_spans[1] < spans[0])
        is_nonoverlapping_C_side = (max_spans[0] > spans[1])
        if (is_nonoverlapping_N_side|is_nonoverlapping_C_side):
            continue
        chain = pdb_seqname.rsplit('_', 1)[-1]
        print('Masking chain {}'.format(chain), flush=True)
        if spans[1]==0: # End position = 0 if no protein in the chain
            continue
        _cmd_color(colors[i], 'chain {} and polymer.protein'.format(chain))
        i += 1
    for chain in nucleic_chains:
        print('Masking chain {}'.format(chain), flush=True)
        _cmd_color(colors[i], 'chain {} and polymer.nucleic'.format(chain))
        i += 1

def set_color_gray(object_names, residue_numberings, gray_value):
    for object_name in object_names:
        if object_name.endswith('_pol_conts'):
            continue
        for ch in pymol.cmd.get_chains(object_name):
            key = object_name+'_'+ch
            if key not in residue_numberings:
                continue
            labels = structure_coordinates.residue_labels(residue_numberings[key], key)
            mapped = labels[labels != '']
            if not mapped.empty:
                _cmd_color('gray{}'.format(gray_value), structure_coordinates.pymol_residue_selection(object_name, ch, mapped))



def _paint_sites_with_hex(object_name, chain_id, sites, hex_value, label):
    if len(sites)==0:
        print('Skipping site painting. No amino acid substitutions: {}'.format(label), flush=True)
        return None
    print('Amino acid sites with {} will be painted with {}.'.format(label, hex_value), flush=True)
    _cmd_color(hex_value, structure_coordinates.pymol_residue_selection(object_name, chain_id, sites))
    return None


def _get_intensity_bin_hex(bin_index, num_bin):
    if num_bin <= 1:
        frac = 1.0
    else:
        frac = (bin_index + 1) / num_bin
    return utility.rgb_to_hex(r=1.0, g=1.0-0.8*frac, b=1.0-0.8*frac)


def _paint_intensity_sites(object_name, chain_id, site_values, label):
    if len(site_values)==0:
        print('Skipping site painting. No amino acid substitutions: {}'.format(label), flush=True)
        return None
    max_value = max(site_values.values())
    if max_value <= 0:
        print('Skipping site painting. Non-positive substitution values: {}'.format(label), flush=True)
        return None
    num_bin = 10
    bins = {i: [] for i in range(num_bin)}
    for site,value in site_values.items():
        frac = min(max(float(value)/max_value, 0.0), 1.0)
        bin_index = int(round(frac * (num_bin-1)))
        bins[bin_index].append(site)
    txt = '{}: max summed substitution probability = {:.4f}'
    print(txt.format(label, max_value), flush=True)
    for bin_index,sites in bins.items():
        if len(sites)==0:
            continue
        hex_value = _get_intensity_bin_hex(bin_index=bin_index, num_bin=num_bin)
        sub_label = '{} (bin {}/{})'.format(label, bin_index+1, num_bin)
        _paint_sites_with_hex(object_name=object_name, chain_id=chain_id, sites=sites, hex_value=hex_value, label=sub_label)
    return None


def _oldness_frac_to_hex(frac):
    frac = min(max(float(frac), 0.0), 1.0)
    if frac <= 0.5:
        t = frac / 0.5
        r,g,b = t,t,1.0-t  # blue -> yellow
    else:
        t = (frac - 0.5) / 0.5
        r,g,b = 1.0,1.0-t,0.0  # yellow -> red
    return utility.rgb_to_hex(r=r, g=g, b=b)


def _get_lineage_hex_by_branch(branch_ids, g):
    if len(branch_ids)==0:
        return dict()
    if len(branch_ids)==1:
        return {int(branch_ids[0]): _oldness_frac_to_hex(1.0)}

    node_by_id = dict()
    for node in g['tree'].traverse():
        node_by_id[int(ete.get_prop(node, "numerical_label"))] = node

    lengths = []
    for branch_id in branch_ids:
        node = node_by_id.get(int(branch_id), None)
        bl = float(getattr(node, 'dist', 0.0)) if (node is not None) else 0.0
        lengths.append(max(bl, 0.0))

    total_len = float(sum(lengths))
    out = dict()
    if total_len <= 0:
        for i,branch_id in enumerate(branch_ids):
            frac = i / (len(branch_ids)-1)
            out[int(branch_id)] = _oldness_frac_to_hex(frac)
        return out

    mid_fracs = []
    cumul = 0.0
    for bl in lengths:
        mid_fracs.append((cumul + bl*0.5) / total_len)
        cumul += bl
    min_mid = min(mid_fracs)
    max_mid = max(mid_fracs)
    span = max_mid - min_mid
    if span <= 0:
        for i,branch_id in enumerate(branch_ids):
            frac = i / (len(branch_ids)-1)
            out[int(branch_id)] = _oldness_frac_to_hex(frac)
        return out
    for branch_id,mid_frac in zip(branch_ids, mid_fracs):
        frac = (mid_frac - min_mid) / span
        out[int(branch_id)] = _oldness_frac_to_hex(frac)
    return out


def _normalize_branch_ids(branch_ids):
    if branch_ids is None:
        return []
    arr = np.asarray(branch_ids, dtype=object)
    arr = np.atleast_1d(arr).reshape(-1)
    if arr.size == 0:
        return []
    normalized = []
    for value in arr.tolist():
        if isinstance(value, (bool, np.bool_)):
            raise ValueError('branch_ids should be integer-like.')
        if isinstance(value, (int, np.integer)):
            normalized.append(int(value))
            continue
        if isinstance(value, (float, np.floating)):
            if (not np.isfinite(value)) or (not float(value).is_integer()):
                raise ValueError('branch_ids should be integer-like.')
            normalized.append(int(value))
            continue
        value_txt = str(value).strip()
        if (value_txt == '') or (not bool(re.fullmatch(r'[+-]?[0-9]+(?:\.0+)?', value_txt))):
            raise ValueError('branch_ids should be integer-like.')
        normalized.append(int(value_txt.split('.', 1)[0]))
    return normalized


def _parse_bool_like(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if pd.isna(value):
        return False
    if isinstance(value, (int, np.integer, float, np.floating)):
        if not np.isfinite(float(value)):
            return False
        return bool(float(value) != 0.0)
    txt = str(value).strip().lower()
    if txt in ['1', 'true', 'yes', 'y', 'on']:
        return True
    if txt in ['0', 'false', 'no', 'n', 'off', '', 'none', 'nan', 'na']:
        return False
    return False


def _resolve_pymol_color_by(g):
    color_by = str(g.get('pymol_color_by', 'auto')).strip().lower()
    if color_by == 'auto':
        return 'vesm' if str(g.get('vep_model', 'none')).strip().lower() != 'none' else 'substitution'
    return color_by


def _vesm_score_hex(score, color_limit):
    color_limit = max(float(color_limit), 1e-12)
    fraction = (float(score) + color_limit) / (2.0 * color_limit)
    fraction = min(max(fraction, 0.0), 1.0)
    red,green,blue,_alpha = plt.get_cmap('coolwarm_r')(fraction)
    return utility.rgb_to_hex(r=float(red), g=float(green), b=float(blue))


def set_vesm_colors(df, g, object_names):
    score_col = 'vesm_structure_llr'
    if score_col not in df.columns:
        print('Skipping VESM site painting because vesm_structure_llr was not found.', flush=True)
        return None
    scores_all = pd.to_numeric(df[score_col], errors='coerce').to_numpy(dtype=np.float64, copy=False)
    finite_scores = scores_all[np.isfinite(scores_all)]
    if finite_scores.shape[0] == 0:
        print('Skipping VESM site painting because no finite scores were available.', flush=True)
        return None
    color_limit = max(
        float(g.get('_vep_color_limit', 0.0)),
        float(np.max(np.abs(finite_scores))),
        1e-6,
    )
    selection_parts = []
    num_bin = 41
    for object_name in object_names:
        if object_name.endswith('_pol_conts'):
            continue
        for chain_id in pymol.cmd.get_chains(object_name):
            codon_site_col = 'codon_site_pdb_{}_{}'.format(object_name, chain_id)
            if codon_site_col not in df.columns:
                continue
            site_values = structure_coordinates.residue_labels(df, object_name + '_' + chain_id).to_numpy()
            valid_site = site_values != ''
            bins = {index: [] for index in range(num_bin)}
            for row_index in np.flatnonzero(valid_site).tolist():
                score = float(scores_all[row_index])
                if not np.isfinite(score):
                    continue
                fraction = (score + color_limit) / (2.0 * color_limit)
                fraction = min(max(fraction, 0.0), 1.0)
                bin_index = int(round(fraction * (num_bin - 1)))
                bins[bin_index].append(site_values[row_index])
            for bin_index,sites in bins.items():
                if len(sites) == 0:
                    continue
                bin_fraction = bin_index / (num_bin - 1)
                bin_score = (bin_fraction * 2.0 * color_limit) - color_limit
                hex_value = _vesm_score_hex(score=bin_score, color_limit=color_limit)
                _paint_sites_with_hex(
                    object_name=object_name,
                    chain_id=chain_id,
                    sites=sites,
                    hex_value=hex_value,
                    label='VESM LLR bin {}/{}'.format(bin_index + 1, num_bin),
                )
                selection_parts.append('(' + structure_coordinates.pymol_residue_selection(object_name, chain_id, sites) + ')')
    if len(selection_parts) > 0:
        _cmd_select('vesm_scored', ' or '.join(selection_parts))
    print(
        'VESM LLR residue colors use a red-white-blue scale centered at 0 with limits '
        '[{:.4g}, {:.4g}]; lower values are more deleterious.'.format(
            -color_limit,
            color_limit,
        ),
        flush=True,
    )
    return None


def set_substitution_colors(df, g, object_names, N_sub_cols):
    if _resolve_pymol_color_by(g) == 'vesm':
        return set_vesm_colors(df=df, g=g, object_names=object_names)
    single_branch_mode = bool(g.get('single_branch_mode', False))
    mode = str(g.get('mode', 'intersection')).lower()
    need_single_prob = (mode not in ['set', 'lineage', 'total'])
    need_total_prob = (mode == 'total')
    need_any2 = (mode not in ['set', 'lineage', 'total']) and (not single_branch_mode)
    single_prob_values = np.zeros(df.shape[0], dtype=np.float64)
    total_prob_values = np.zeros(df.shape[0], dtype=np.float64)
    if len(N_sub_cols) != 0:
        n_sub_frame = df.loc[:, N_sub_cols]
        if need_single_prob:
            single_prob_values = pd.to_numeric(
                n_sub_frame.max(axis=1),
                errors='coerce',
            ).fillna(0.0).to_numpy(dtype=np.float64, copy=False)
        if need_total_prob:
            total_prob_values = pd.to_numeric(
                n_sub_frame.sum(axis=1),
                errors='coerce',
            ).fillna(0.0).to_numpy(dtype=np.float64, copy=False)
    if need_any2 and ('OCNany2spe' in df.columns):
        any2spe_values = pd.to_numeric(df['OCNany2spe'], errors='coerce').fillna(0.0).to_numpy(dtype=np.float64, copy=False)
    else:
        any2spe_values = np.zeros(df.shape[0], dtype=np.float64)
    if need_any2 and ('OCNany2dif' in df.columns):
        any2dif_values = pd.to_numeric(df['OCNany2dif'], errors='coerce').fillna(0.0).to_numpy(dtype=np.float64, copy=False)
    else:
        any2dif_values = np.zeros(df.shape[0], dtype=np.float64)
    for object_name in object_names:
        if object_name.endswith('_pol_conts'):
            continue
        for ch in pymol.cmd.get_chains(object_name):
            codon_site_col = 'codon_site_pdb_'+object_name+'_'+ch
            if codon_site_col not in df.columns:
                continue
            labels = structure_coordinates.residue_labels(df, object_name + '_' + ch)
            site_values = labels.to_numpy()
            valid_site_mask = site_values != ''
            if mode=='set':
                if 'N_set_expr' not in df.columns:
                    print('Skipping site painting. N_set_expr column was not found for --mode set.', flush=True)
                    continue
                selected_sites = []
                for i, codon_site in labels.items():
                    if not codon_site:
                        continue
                    if _parse_bool_like(df.at[i, 'N_set_expr']):
                        selected_sites.append(codon_site)
                _paint_sites_with_hex(
                    object_name=object_name,
                    chain_id=ch,
                    sites=selected_sites,
                    hex_value=utility.rgb_to_hex(r=1.0, g=0.0, b=0.0),
                    label='set_expr_N',
                )
                continue
            if mode=='total':
                mapped_sites = site_values
                site_values = dict()
                qualifying_mask = valid_site_mask & (total_prob_values >= float(g.get('min_single_prob', 0.8)))
                for codon_site, total_sub in zip(mapped_sites[qualifying_mask], total_prob_values[qualifying_mask]):
                    site_values[codon_site] = max(site_values.get(codon_site, 0.0), float(total_sub))
                _paint_intensity_sites(
                    object_name=object_name,
                    chain_id=ch,
                    site_values=site_values,
                    label='total_N',
                )
                continue
            if mode=='lineage':
                lineage_branch_ids = _normalize_branch_ids(g.get('branch_ids', []))
                if len(lineage_branch_ids) == 0:
                    print('Skipping site painting. No branch IDs were provided for lineage mode.', flush=True)
                    continue
                lineage_pairs = [(bid, 'N_sub_' + str(bid)) for bid in lineage_branch_ids if ('N_sub_' + str(bid)) in df.columns]
                if len(lineage_pairs) == 0:
                    print('Skipping site painting. No N_sub_* columns matched lineage branch IDs.', flush=True)
                    continue
                lineage_branch_ids = [bid for bid,_ in lineage_pairs]
                lineage_cols = [col for _,col in lineage_pairs]
                branch_hex = _get_lineage_hex_by_branch(lineage_branch_ids, g=g)
                site_by_branch = {bid: [] for bid in lineage_branch_ids}
                lineage_min_prob = float(g.get('min_single_prob', 0.8))
                for i, codon_site in labels.items():
                    if not codon_site:
                        continue
                    vals = df.loc[i, lineage_cols].to_numpy(dtype=float)
                    if vals.shape[0]==0:
                        continue
                    qualifying = np.where(vals >= lineage_min_prob)[0]
                    if qualifying.shape[0]==0:
                        continue
                    # Stratigraphy mode: assign a site to the oldest lineage branch
                    # with sufficiently high substitution probability.
                    selected_index = int(qualifying.min())
                    branch_id = lineage_branch_ids[selected_index]
                    site_by_branch[branch_id].append(codon_site)
                for branch_id in lineage_branch_ids:
                    label = 'lineage_branch_{}'.format(branch_id)
                    _paint_sites_with_hex(
                        object_name=object_name,
                        chain_id=ch,
                        sites=site_by_branch[branch_id],
                        hex_value=branch_hex[branch_id],
                        label=label,
                    )
                continue
            color_sites = dict()
            color_sites['OCNany2spe'] = []
            color_sites['OCNany2dif'] = []
            color_sites['single_sub'] = []
            has_any2spe = ('OCNany2spe' in df.columns) and (not single_branch_mode)
            has_any2dif = ('OCNany2dif' in df.columns) and (not single_branch_mode)
            min_combinat_prob = float(g.get('min_combinat_prob', 0.5))
            min_single_prob = float(g.get('min_single_prob', 0.8))
            selected_site_values = site_values[valid_site_mask]
            if has_any2spe:
                spe_mask = valid_site_mask & (any2spe_values >= min_combinat_prob) & (any2dif_values <= any2spe_values)
                color_sites['OCNany2spe'] = selected_site_values[np.flatnonzero(spe_mask[valid_site_mask])].tolist()
            if has_any2dif:
                dif_mask = valid_site_mask & (any2dif_values >= min_combinat_prob) & (any2dif_values > any2spe_values)
                color_sites['OCNany2dif'] = selected_site_values[np.flatnonzero(dif_mask[valid_site_mask])].tolist()
            occupied_mask = np.zeros(df.shape[0], dtype=bool)
            if has_any2spe:
                occupied_mask |= spe_mask
            if has_any2dif:
                occupied_mask |= dif_mask
            single_mask = valid_site_mask & (~occupied_mask) & (single_prob_values >= min_single_prob)
            color_sites['single_sub'] = selected_site_values[np.flatnonzero(single_mask[valid_site_mask])].tolist()
            if single_branch_mode:
                color_sites['single_branch_N'] = copy.deepcopy(color_sites['single_sub'])
                del color_sites['OCNany2spe']
                del color_sites['OCNany2dif']
                del color_sites['single_sub']
            for key in color_sites.keys():
                if key=='OCNany2spe':
                    hex_value = utility.rgb_to_hex(r=1, g=0, b=0)
                elif key=='OCNany2dif':
                    hex_value = utility.rgb_to_hex(r=0, g=0, b=1)
                elif key=='single_sub':
                    hex_value = utility.rgb_to_hex(r=0.4, g=0.4, b=0.4)
                elif key=='single_branch_N':
                    hex_value = utility.rgb_to_hex(r=0.5, g=0, b=0.5)
                else:
                    continue
                _paint_sites_with_hex(
                    object_name=object_name,
                    chain_id=ch,
                    sites=color_sites[key],
                    hex_value=hex_value,
                    label=key,
                )
                if key in ['OCNany2spe','OCNany2dif'] and len(color_sites[key])>0:
                    selection = structure_coordinates.pymol_residue_selection(object_name, ch, color_sites[key])
                    _cmd_set('transparency', 0.3, selection)

def write_pymol_session(df, g):
    output_safety.validate_destination(g['session_file_path'])
    df = df.reset_index(drop=True)
    _cmd_set('seq_view', 1)
    _cmd_set('surface_quality', int(g.get('pymol_surface_quality', -1)))
    if g['remove_solvent']:
        _cmd_remove('solvent')
    if g['remove_ligand']:
        molecule_codes = g['remove_ligand'].split(',')
        for molecule_code in molecule_codes:
            _cmd_remove('resn '+molecule_code)
    has_organic_ligand = _has_organic_ligand()
    if has_organic_ligand:
        _cmd_preset_ligand_sites_trans_hq(selection='all')
    _cmd_hide('wire')
    _cmd_hide('ribbon')
    _cmd_show('cartoon')
    _cmd_set('transparency', g['pymol_transparency'], 'polymer.protein')
    _cmd_show('surface')
    object_names = pymol.cmd.get_names()
    #residue_numberings = get_residue_numberings()
    #set_color_gray(object_names, residue_numberings, gray_value=g['pymol_gray'])
    _cmd_color('gray{}'.format(g['pymol_gray']), 'polymer.protein')
    if has_organic_ligand:
        _cmd_color_organic()
    N_sub_cols = df.columns[df.columns.str.startswith('N_sub_')]
    set_substitution_colors(df, g, object_names, N_sub_cols)
    if g['mask_subunit']:
        mask_subunit(g)
    _cmd_zoom()
    pymol.cmd.deselect()
    pymol.cmd.save(g['session_file_path'])

def quit_pymol():
    pymol.cmd.quit(code=0)

def save_six_views(selection='all', 
                   prefix='tmp.csubst.pymol', 
                   width=900, 
                   height=900, 
                   dpi=300, 
                   ray=True):
    """
    Saves six images of the selected object from +X, -X, +Y, -Y, +Z, -Z directions.
    """
    
    # Each direction is 18 floats:
    #   1) 3x3 rotation matrix = 9 floats
    #   2) camera position (3 floats)
    #   3) front, back (2 floats)
    #   4) perspective (1 float)
    #   5) origin shift (3 floats)
    directions = {
        'pos_x': [
            # Rotation: point the camera along +X => +X points "out of screen"
            0.0,  0.0, -1.0,   # row1
            0.0,  1.0,  0.0,   # row2
            1.0,  0.0,  0.0,   # row3
            
            # Camera position (move camera +X):
            100.0, 0.0, 0.0,
            
            # front plane, back plane:
            0.0, 200.0,
            
            # perspective (1.0 => perspective on, -1 or 0 => orthoscopic):
            1.0,
            
            # origin translation:
            0.0, 0.0, 0.0
        ],
        'neg_x': [
            0.0,  0.0,  1.0,
            0.0,  1.0,  0.0,
           -1.0,  0.0,  0.0,
           
           -100.0, 0.0, 0.0,
           0.0, 200.0,
           1.0,
           0.0, 0.0, 0.0
        ],
        'pos_y': [
            # Camera along +Y => +Y out of screen
            1.0,  0.0,  0.0,
            0.0,  0.0, -1.0,
            0.0,  1.0,  0.0,
            
            0.0, 100.0, 0.0,
            0.0, 200.0,
            1.0,
            0.0, 0.0, 0.0
        ],
        'neg_y': [
            1.0,  0.0,  0.0,
            0.0,  0.0,  1.0,
            0.0, -1.0,  0.0,
            
            0.0, -100.0, 0.0,
            0.0, 200.0,
            1.0,
            0.0, 0.0, 0.0
        ],
        'pos_z': [
            # Camera along +Z => +Z out of screen
            1.0,  0.0,  0.0,
            0.0,  1.0,  0.0,
            0.0,  0.0,  1.0,
            
            0.0, 0.0, 100.0,
            0.0, 200.0,
            1.0,
            0.0, 0.0, 0.0
        ],
        'neg_z': [
            1.0,  0.0,  0.0,
            0.0,  1.0,  0.0,
            0.0,  0.0, -1.0,
            
            0.0, 0.0, -100.0,
            0.0, 200.0,
            1.0,
            0.0, 0.0, 0.0
        ],
    }

    prefix = runtime.temp_path(prefix)
    for direction, view in directions.items():
        pymol.cmd.set_view(view)
        pymol.cmd.zoom(selection, buffer=0.5)  
        
        filename = f"{prefix}_{direction}.png"
        pymol.cmd.png(filename, width=width, height=height, dpi=dpi, ray=ray)
        print(f"Saved {filename}")
    return None

def save_6view_pdf(image_prefix='tmp.csubst.pymol', 
                   directions=None, 
                   pdf_filename='6view.pdf'):
    """
    Combines the 6 saved view images into a single PDF with 2 columns and 3 rows.

    Parameters
    ----------
    image_prefix : str
        Common prefix used when saving the 6 PNG images with save_six_views.
    directions : list of str
        List of the view directions in the order you want them arranged.
        Default is ['pos_x','neg_x','pos_y','neg_y','pos_z','neg_z'].
    pdf_filename : str
        Name of the output PDF file.
    """
    image_prefix = runtime.temp_path(image_prefix)
    if directions is None:
        directions = ['pos_x','neg_x','pos_y','neg_y','pos_z','neg_z']

    # Create a figure with 3 rows & 2 columns
    from csubst.plotting import configure_text_rendering

    configure_text_rendering(plt)
    fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(7.2, 9.7))

    for idx, direction in enumerate(directions):
        row = idx // 2
        col = idx % 2
        ax = axes[row, col]
        
        # Construct filename for each view image
        img_file = f"{image_prefix}_{direction}.png"
        
        if not os.path.isfile(img_file):
            print(f"Warning: {img_file} not found. Skipping.")
            ax.axis('off')
            ax.set_title(f"{direction} (missing)")
            continue
        
        # Read and show image
        img = plt.imread(img_file)
        ax.imshow(img)
        
        # Remove axes ticks
        ax.axis('off')
        
        # Optionally label each subplot
        ax.set_title(direction)

    plt.tight_layout()
    output_safety.validate_destination(pdf_filename)
    plt.savefig(pdf_filename)
    plt.close(fig)
    print(f"Saved 6-view PDF as {pdf_filename}")
    return None

def get_num_chain():
    """
    Get the number of chains in the PDB file.
    """
    chains = pymol.cmd.get_chains('all')
    num_chain = len(chains)
    return num_chain
