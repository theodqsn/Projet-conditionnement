import math
import numpy as np


def brique_translation_simple(arrangement, indicateurs, reglages_brique):
    '''
    arrangement : objet Arrangement
    indicateurs : objet Indicateurs
    reglages_brique : dico 
    '''
    if reglages_brique['bibos_concernes'] == "min" : 
        # Ne fait bouger que les deux plus proches, à l'opposé l'un de l'autre,
        # selon la direction de la paire la plus proche parmi les 4 combinaisons (centres / mandrins)
        bibos_min = indicateurs.bibos_min # on récupère les numeros
        coeff = reglages_brique['coefficient_translation_simple']

        idx_1 = bibos_min[0]
        idx_2 = bibos_min[1]

        centre_1 = arrangement.centres_norm_2d[idx_1]
        petit_centre_1 = arrangement.petit_centre(idx_1)
        centre_2 = arrangement.centres_norm_2d[idx_2]
        petit_centre_2 = arrangement.petit_centre(idx_2)

        # Les 4 paires possibles entre les 2 bibos
        paires = [
            (centre_1, centre_2),
            (centre_1, petit_centre_2),
            (petit_centre_1, centre_2),
            (petit_centre_1, petit_centre_2)
        ]

        # Recherche de la paire ayant la distance au carré minimale
        distances_sq = [np.sum((pt_1 - pt_2)**2) for pt_1, pt_2 in paires]
        pt_1_min, pt_2_min = paires[np.argmin(distances_sq)]

        direction_1 = pt_1_min - pt_2_min
        direction_2 = - direction_1

        arrangement.centres_norm_2d[idx_1] += coeff * direction_1
        arrangement.centres_norm_2d[idx_2] += coeff * direction_2

        # On précise quels bibos on a modifiés afin de s'épargner des calculs inutiles
        indicateurs.bibos_modifies.update([idx_1, idx_2])

    elif reglages_brique['bibos_concernes'] == "tous" :
        # Déplace chaque bibo à l'opposé de son voisin le plus proche,
        # selon la direction de la paire la plus proche parmi les 4 combinaisons
        coeff = reglages_brique['coefficient_translation_simple']
        voisins = indicateurs.voisins_proches() # tableau (n,)
        petits_centres = arrangement.petits_centres()
        
        n_bibos = arrangement.nombre
        deplacements = np.zeros_like(arrangement.centres_norm_2d)

        for i in range(n_bibos):
            j = int(voisins[i]) # indice du voisin le plus proche du bibo i

            centre_i = arrangement.centres_norm_2d[i]
            petit_centre_i = petits_centres[i]
            centre_j = arrangement.centres_norm_2d[j]
            petit_centre_j = petits_centres[j]

            paires = [
                (centre_i, centre_j),
                (centre_i, petit_centre_j),
                (petit_centre_i, centre_j),
                (petit_centre_i, petit_centre_j)
            ]

            distances_sq = [np.sum((pt_i - pt_j)**2) for pt_i, pt_j in paires]
            # On cherche à récupérer les points les plus proches afin de savoir dans quelle direction éloigner les bibos
            pt_i_min, pt_j_min = paires[np.argmin(distances_sq)]

            # Direction pour éloigner le bibo i de son voisin j
            deplacements[i] = coeff * (pt_i_min - pt_j_min)

        # Application synchrone des déplacements à tous les bibos
        arrangement.centres_norm_2d += deplacements

        # On précise que tous les bibos ont été modifiés
        indicateurs.tous_modifies = True

    else : 
        raise Exception("Remplir bibos_concernes dans reglages_briques")


def brique_rotation_simple_un_bibo(arrangement, indicateurs, reglages_brique):

    if reglages_brique['bibos_concernes'] == "min" : 
        # Ne fait varier que les angles des bibos les plus proches
        # Ne fait bouger que les deux plus proches, à l'opposé l'un de l'autre, d'une distance angulaire
        # en gros proportionnelle à coeff et à la distance entre le mandrin et son projeté

        bibos_min = indicateurs.bibos_min # on récupère les numeros
        coeff = reglages_brique['coefficient_rotation_simple']

        idx_1 = bibos_min[0]
        idx_2 = bibos_min[1]

        centre_1 = arrangement.centres_norm_2d[idx_1]
        centre_2 = arrangement.centres_norm_2d[idx_2]
        angle_1 = arrangement.angles[idx_1]
        angle_2 = arrangement.angles[idx_2]
        
        petit_centre_1 = arrangement.petit_centre(idx_1)
        petit_centre_2 = arrangement.petit_centre(idx_2)

        ## Considérons le bibo 1. On regarde quoi (mandrin2 ou rouleau2) est le plus proche du mandrin1
        dist_1_sur_centre_2 = (petit_centre_1[0] - centre_2[0])**2 + (petit_centre_1[1] - centre_2[1])**2
        dist_1_sur_petit_2 = (petit_centre_1[0] - petit_centre_2[0])**2 + (petit_centre_1[1] - petit_centre_2[1])**2

        if dist_1_sur_centre_2 < dist_1_sur_petit_2 :
            projection_1_sur_2 = centre_2
        else :
            projection_1_sur_2 = petit_centre_2

        dy_1 = projection_1_sur_2[1] - petit_centre_1[1]
        dx_1 = projection_1_sur_2[0] - petit_centre_1[0]

        if dx_1 == 0 and dy_1 == 0 :
            raise Exception("le mandrin est sur un autre bibo")

        ## Idem bibo 2. On regarde quoi (mandrin1 ou rouleau1) est le plus proche du mandrin2
        dist_2_sur_centre_1 = (petit_centre_2[0] - centre_1[0])**2 + (petit_centre_2[1] - centre_1[1])**2
        dist_2_sur_petit_1 = (petit_centre_2[0] - petit_centre_1[0])**2 + (petit_centre_2[1] - petit_centre_1[1])**2

        if dist_2_sur_centre_1 < dist_2_sur_petit_1 :
            projection_2_sur_1 = centre_1
        else :
            projection_2_sur_1 = petit_centre_1

        dy_2 = projection_2_sur_1[1] - petit_centre_2[1]
        dx_2 = projection_2_sur_1[0] - petit_centre_2[0]

        if dx_2 == 0 and dy_2 == 0 :
            raise Exception("le mandrin est sur un autre bibo")

        fonction_intensite = reglages_brique['fonction_intensite_angulaire']
        coeff_1 = fonction_intensite(-math.sin(angle_1)*(-dx_1) + math.cos(angle_1)*(-dy_1)) * coeff
        coeff_2 = fonction_intensite(-math.sin(angle_2)*(-dx_2) + math.cos(angle_2)*(-dy_2)) * coeff

        arrangement.angles[idx_1] += coeff_1
        arrangement.angles[idx_2] += coeff_2

        # Indication des modifications apportées
        indicateurs.bibos_modifies.update([idx_1, idx_2])

    elif reglages_brique['bibos_concernes'] == "tous" :
        ...

    else: 
        raise Exception("Remplir bibos_concernes dans reglages_briques")


def brique_translation_rotation_simple(arrangement, indicateurs, reglages_brique):
    '''
    arrangement : objet Arrangement
    indicateurs : objet Indicateurs
    reglages_brique : dico 
    '''
    if reglages_brique['bibos_concernes'] == "min" : 
        # Effectue simultanément une translation pour éloigner les points les plus proches
        # et une rotation des mandrins selon le projeté le plus proche

        bibos_min = indicateurs.bibos_min # on récupère les numeros
        coeff_trans = reglages_brique['coefficient_translation_simple']
        coeff_rot = reglages_brique['coefficient_rotation_simple']

        idx_1 = bibos_min[0]
        idx_2 = bibos_min[1]

        centre_1 = arrangement.centres_norm_2d[idx_1]
        centre_2 = arrangement.centres_norm_2d[idx_2]
        angle_1 = arrangement.angles[idx_1]
        angle_2 = arrangement.angles[idx_2]

        petit_centre_1 = arrangement.petit_centre(idx_1)
        petit_centre_2 = arrangement.petit_centre(idx_2)

        # --- 1. PAS DE TRANSLATION ---
        paires = [
            (centre_1, centre_2),
            (centre_1, petit_centre_2),
            (petit_centre_1, centre_2),
            (petit_centre_1, petit_centre_2)
        ]

        distances_sq = [np.sum((pt_1 - pt_2)**2) for pt_1, pt_2 in paires]
        pt_1_min, pt_2_min = paires[np.argmin(distances_sq)]

        direction_1 = pt_1_min - pt_2_min
        direction_2 = - direction_1

        arrangement.centres_norm_2d[idx_1] += coeff_trans * direction_1
        arrangement.centres_norm_2d[idx_2] += coeff_trans * direction_2

        # --- 2. PAS DE ROTATION ---
        # Recalcul des centres des mandrins après la translation
        petit_centre_1 = arrangement.petit_centre(idx_1)
        petit_centre_2 = arrangement.petit_centre(idx_2)

        ## Bibo 1 : recherche du projeté le plus proche
        if np.sum((petit_centre_1 - centre_2)**2) < np.sum((petit_centre_1 - petit_centre_2)**2) :
            projection_1_sur_2 = centre_2
        else :
            projection_1_sur_2 = petit_centre_2

        dy_1 = projection_1_sur_2[1] - petit_centre_1[1]
        dx_1 = projection_1_sur_2[0] - petit_centre_1[0]

        if dx_1 == 0 and dy_1 == 0 :
            raise Exception("le mandrin est sur un autre bibo")

        ## Bibo 2 : recherche du projeté le plus proche
        if np.sum((petit_centre_2 - centre_1)**2) < np.sum((petit_centre_2 - petit_centre_1)**2) :
            projection_2_sur_1 = centre_1
        else :
            projection_2_sur_1 = petit_centre_1

        dy_2 = projection_2_sur_1[1] - petit_centre_2[1]
        dx_2 = projection_2_sur_1[0] - petit_centre_2[0]

        if dx_2 == 0 and dy_2 == 0 :
            raise Exception("le mandrin est sur un autre bibo")

        # Calcul de l'intensité de rotation
        fonction_intensite = reglages_brique['fonction_intensite_angulaire']
        coeff_1 = fonction_intensite(-math.sin(angle_1)*(-dx_1) + math.cos(angle_1)*(-dy_1)) * coeff_rot
        coeff_2 = fonction_intensite(-math.sin(angle_2)*(-dx_2) + math.cos(angle_2)*(-dy_2)) * coeff_rot

        arrangement.angles[idx_1] += coeff_1
        arrangement.angles[idx_2] += coeff_2

        # Indication des modifications apportées
        indicateurs.bibos_modifies.update([idx_1, idx_2])

    elif reglages_brique['bibos_concernes'] == "tous" :
        ...

    else: 
        raise Exception("Remplir bibos_concernes dans reglages_briques")