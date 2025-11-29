% 定义输入变量  
syms x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13 x14 x15 x16 x17 x18 x19 x20 x21 x22 x23 x24 x25 x26 x27 x28 x29 x30 x31 x32  
Xm = [x1; x2; x3; x4; x5; x6; x7; x8; x9; x10; x11; x12; x13; x14; x15; x16; x17; x18; x19; x20; x21; x22; x23; x24; x25; x26; x27; x28; x29; x30; x31; x32];  

% 初始化存储各被试系数的矩阵  
num_subjects = 8;   
num_terms = 528;  
coefficients = zeros(num_subjects, num_terms); 

subject_index = 1; 

for subject = 1:num_subjects+1  
    if subject == 9  
        continue;  
    end    
    weight_file = sprintf('D:\\code\\xx\\output\\bci_iv_2a\\TransNetDD\\sub%d\\2025-01-18--20-51\\subject_%d\\1_18_9_2a_new_300+model_weight%d.mat', subject, subject, subject);  
    weights = load(weight_file);  

    W_fc0 = weights.fc0_weight;  
    W_dd = weights.dd_weight;  
    W_fc_output = single(ones(1, 16));  

    % 前向传播   
    Z_fc0 = W_fc0 * Xm;  
    c = Z_fc0;  
    Z_dd = W_dd * c;  
    A = Z_dd .* c;  
    RY = W_fc_output * A;   

    % 提取系数  
    [c, t] = coeffs(RY(1, 1), [x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13 x14 x15 x16 x17 x18 x19 x20 x21 x22 x23 x24 x25 x26 x27 x28 x29 x30 x31 x32]);  

    coefficients(subject_index, :) = double(c);  
    subject_index = subject_index + 1;  
end  

% 单样本t检验
p_values = zeros(1, num_terms);  
for term = 1:num_terms  
    [~, p] = ttest(coefficients(:, term), 0);  
    p_values(term) = p;  
end  

% 过滤筛选
significant_terms = find(p_values < 0.05);  
significant_p_values = p_values(significant_terms);  
significant_coefficients = coefficients(:, significant_terms);  

% 结果 
disp('Significant terms with p-value < 0.05:');  
for i = 1:length(significant_terms)  
    fprintf('Term %d: p-value = %.4f, Coefficients = [%s]\n', significant_terms(i), significant_p_values(i), num2str(significant_coefficients(:, i)'));  
end  


% 保存
common_significant_terms = [];  
for term = 1:num_terms  
    if all(p_values(term) < 0.05)  
        common_significant_terms = [common_significant_terms, term];  
    end  
end  

common_significant_coefficients = coefficients(:, common_significant_terms);  
  
common_significant_info = struct();  
common_significant_info.terms = common_significant_terms;   
common_significant_info.coefficients = common_significant_coefficients;  
common_significant_expressions = t(common_significant_terms);
common_significant_expressions_str = string(common_significant_expressions);

save('common_relation_items.mat', 'common_significant_info');  
save('common_relation_items.mat', 'common_significant_expressions_str', '-v7.3');




