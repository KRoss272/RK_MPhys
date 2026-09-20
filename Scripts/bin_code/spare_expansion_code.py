    """Now we would like to expand the sum around both the roots and the poles of the overall function"""
    """We do this it this way because we know the integral well so there is no point complicating the expansion over it
    
    poles = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    funcatroot = np.zeros(len(q_sq))
    #First expand the sum around the function roots we calculated
    for i in range(len(roots)):

        
        if numeric_derivatives == True:
            df_one = d1(summation, roots[i], n_sq, alpha)    
            df_two = d2(summation, roots[i], n_sq, alpha)       
            df_three = d3(summation, roots[i], n_sq, alpha)      
            df_four = d4(summation, roots[i], n_sq, alpha)

            series_coeff_numeric = np.array([summation(roots[i], n_sq, alpha), df_one, df_two, df_three, df_four])
       
        else:
            series_coeff = get_coeffs(n_sq, roots[i], order)
            print(series_coeff)
        
        """
        print(f"Fractional difference between numerical and analytical root expansions: {(series_coeff - series_coeff_numeric)/series_coeff_numeric}")
            
        Print off coefficients for root expansion here
        print(series_coeff) 
        print(                                                                )
        """
        
        q_low, q_high = convergance(roots[i], poles)
        #Restrict q_sq to be values within the radius of convergance of the series
        q_roots = q_sq[np.where((q_sq > q_low) & (q_sq < q_high))]
        
      
        #sum up expansion terms w/familiar Taylor formula
        sum_series = 0
        for j in range(len(series_coeff)):
            
            sum_series += (series_coeff[j]/factorial(j)) * np.power((q_roots - roots[i]), j)
            
        func_roots = sum_series - integral(q_roots, alpha)

        funcatroot[np.where((q_sq > q_low) & (q_sq < q_high))] = func_roots
        
        #plt.plot(q_roots, func_roots, color = 'green', linestyle = 'dashed')
    
    
    print(                                                                    )
    
    #Now we seperate out the poles and then expand the remaining sum around those q^2 values
    

    func_full = np.zeros(len(q_sq))

   
    for i in range(len(poles)):
        pole = poles[i]
        
        #This seperates out the poles
        n_pr = n_sq[n_sq != pole]
        degen = len(n_sq) - len(n_pr)
        
        #This is the portion of coefficients calculated for the section we removed.
        coeff = coeff_calc(order, degen)
        
        if numeric_derivatives == True:
            
            df_one = d1(summation, pole, n_pr, alpha)
            df_two = d2(summation, pole, n_pr, alpha)
            df_three = d3(summation, pole, n_pr, alpha)
            df_four = d4(summation, pole, n_pr, alpha)
        
            series_coeff_numeric = np.array([summation(pole, n_pr, alpha), df_one, df_two, df_three, df_four])
                      
        else:
            series_coeff = get_coeffs(n_pr, pole, order)
            

        series_coeff = series_coeff + coeff 
        

        #Restrict q_sq to values within the radius of convergence
        q_low, q_high = convergance(pole, poles)   
        
        
        q_pole = q_sq[np.where((q_sq > q_low) & (q_sq < q_high))]

        
        #Sum up expansion terms
        S_pole_removed = 0
        for j in range(len(series_coeff)):
                    
            S_pole_removed += (series_coeff[j]/factorial(j)) * np.power((q_pole - pole), j)
                 
        
        #Our expansion is actually a laurentz series so we have to add in the c_{-1} term
        laurent_term = degen/(q_pole - pole)
        
        #This is now an estimation of the sum around the poles
        sum_full = S_pole_removed + laurent_term
        
        #So the full function is given by this, noting that we know the integral exactly
        func_poles = sum_full - integral(q_pole, alpha)
        
        

        if i > 0:
            q_inter, qp_ind, qt_ind = np.intersect1d(q_pole, q_temp, assume_unique = True, return_indices = True)
            
            q_inter, q_ind, _ = np.intersect1d(q_sq, q_inter, assume_unique = True, return_indices = True)
            Z_temp = Z[q_ind]
            func_temp = func_temp[qt_ind]
            func_poles_intersect = func_poles[qp_ind]

            func_intersection = np.zeros(len(q_inter))
            for j in range(len(q_inter)):
                
                if abs(Z_temp[j] - func_temp[j]) < abs(Z_temp[j] - func_poles_intersect[j]):
                    func_intersection[j] = func_temp[j]

                else:
                    func_intersection[j] = func_poles_intersect[j]

            func_poles[qp_ind] = func_intersection

            func_full[np.where((q_sq > q_low) & (q_sq < q_high))] = func_poles

        else:
            func_full[np.where((q_sq > q_low) & (q_sq < q_high))] = func_poles
       
        func_temp = sum_full - integral(q_pole, alpha)
        q_temp = q_sq[np.where((q_sq > q_low) & (q_sq < q_high))]
        
     
            
        #plt.plot(q_pole, func_poles, color = 'orange', linestyle = 'dashed')


    func_best = np.zeros(len(Z))

    

    delta1 = abs(func_full - Z)
    delta2 = abs(funcatroot - Z)

    func_best[delta1 <= delta2] = func_full[delta1 <= delta2] 
    func_best[delta2 < delta1] = funcatroot[delta2 < delta1]
    """
